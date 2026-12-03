# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

"""Local Nexus endpoints used by the CUDA-Q Helios client, backed by Selene."""
import base64
import subprocess
from uuid import uuid4

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
import yaml

from . import selene

router = APIRouter()
programs: dict[str, bytes] = {}
decoder_configs: dict[str, str] = {}
# Selene completes a job synchronously. Its single QSYS result uses the job ID.
results: dict[str, str] = {}
project = {
    "id": "mock-project",
    "type": "project",
    "attributes": {
        "name": "MockProject"
    }
}


@router.post("/auth/login")
def login():
    return {"id-token": "mock-token", "refresh-token": "mock-refresh"}


@router.post("/auth/tokens/refresh")
def refresh(response: Response):
    response.set_cookie("myqos_id", "mock_api_key")
    return {"message": "Token refreshed"}


@router.get("/api/projects/v1beta2")
def list_projects():
    return {"data": [project]}


@router.get("/api/projects/v1beta2/{project_id}")
def get_project(project_id: str):
    if project_id != project["id"]:
        raise HTTPException(404, "Unknown project")
    return {"data": project}


def upload_contents(payload):
    try:
        contents = payload["data"]["attributes"]["contents"]
        return base64.b64decode(contents, validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "Expected base64 upload contents") from exc


@router.post("/api/qir/v1beta/")
def upload_program(payload: dict):
    program_id = str(uuid4())
    programs[program_id] = upload_contents(payload)
    return {"data": {"id": program_id, "type": "qir"}}


@router.post("/api/gpu_decoder_configs/v1beta/")
def upload_decoder(payload: dict):
    try:
        config = upload_contents(payload).decode()
        yaml.safe_load(config)
    except (UnicodeError, yaml.YAMLError) as exc:
        raise HTTPException(400, "Invalid decoder YAML") from exc
    config_id = str(uuid4())
    decoder_configs[config_id] = config
    return {"data": {"id": config_id, "type": "gpu_decoder_config"}}


@router.post("/api/jobs/v1beta3/")
def create_job(payload: dict, request: Request):
    attributes = payload.get("data", {}).get("attributes", {})
    definition = attributes.get("definition", {})
    backend = definition.get("backend_config", {})
    items = definition.get("items", [])
    if backend.get("system_name") != "Helios-1E" or len(items) != 1:
        raise HTTPException(400, "Expected one Helios-1E job item")
    item = items[0]
    shots, qubits = item.get("n_shots"), item.get("n_qubits")
    if any(type(n) is not int or n < 1 for n in (shots, qubits)):
        raise HTTPException(400, "Expected positive n_shots and n_qubits")
    if item.get("max_cost", 0) <= 0:
        raise HTTPException(400, "Expected a positive per-item max_cost")
    model = backend.get("emulator_config", {}).get("error_model",
                                                   {}).get("type")
    if model not in (None, "NoErrorModel"):
        raise HTTPException(
            400, "Supported noise settings are ideal and default Helios-alpha")
    try:
        program = programs[item["program_id"]]
        decoder_id = definition.get("gpu_decoder_config_id")
        config = decoder_configs[decoder_id] if decoder_id is not None else None
    except KeyError as exc:
        raise HTTPException(
            400, "Unknown QIR program or GPU decoder config") from exc

    job_id = str(uuid4())
    try:
        noisy = model is None
        results[job_id] = selene.execute(
            program, config, qubits, shots, noisy,
            leakage_as_depol=request.app.state.leakage_as_depol)
    except (OSError, RuntimeError, ValueError,
            subprocess.TimeoutExpired) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        "data": {
            "id": job_id,
            "type": "job",
            "attributes": {
                "name": attributes.get("name", ""),
                "status": {
                    "status": "COMPLETED"
                }
            }
        }
    }


@router.get("/api/jobs/v1beta3/{job_id}")
def job_status(job_id: str):
    if job_id not in results:
        raise HTTPException(404, "Unknown job")
    return {
        "data": {
            "id": job_id,
            "attributes": {
                "status": {
                    "status": "COMPLETED"
                },
                "definition": {
                    "items": [{
                        "result_id": job_id,
                        "result_type": "QSYS"
                    }]
                }
            }
        }
    }


@router.get("/api/qsys_results/v1beta2/partial/{result_id}")
def qsys_result(result_id: str, version: int):
    if version != 3:
        raise HTTPException(400, "Expected QSYS result version 3")
    if result_id not in results:
        raise HTTPException(404, "Unknown result")
    return {
        "data": {
            "id": result_id,
            "attributes": {
                "results": results[result_id]
            },
            "relationships": {
                "program": {
                    "data": {
                        "type": "qir"
                    }
                }
            }
        }
    }


# Both routes speak the same Nexus protocol. Each job takes its noise model
# from its endpoint so concurrent experiments can share one loopback server.
def mock_app(*, leakage_as_depol):
    api = FastAPI(title="CUDA-Q Logical Selene mock")
    api.state.leakage_as_depol = leakage_as_depol
    api.include_router(router)
    return api


app = mock_app(leakage_as_depol=False)
app.mount("/leakage-as-depol", mock_app(leakage_as_depol=True))
