"""Tests for ComfyUI API-to-UI workflow converter and push-to-comfyui endpoint."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.adapters.comfy_converter import (
    convert_api_prompt_to_ui_workflow,
    sanitize_comfy_workflow_filename,
)
from tests.conftest import (
    login_admin,
    login_as,
    make_settings,
    seed_ready_runtime,
)


def _sample_object_info() -> dict[str, Any]:
    return {
        "UNETLoader": {
            "input": {
                "required": {
                    "unet_name": [["flux2_dev_fp8.safetensors"], {}],
                    "weight_dtype": [["default", "fp8_e4m3fn"], {}],
                }
            },
            "input_order": {"required": ["unet_name", "weight_dtype"]},
            "output": ["MODEL"],
            "output_name": ["MODEL"],
        },
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [["qwen_3_06b_base.safetensors"], {}],
                    "type": [["stable_diffusion", "lumina2"], {}],
                    "device": [["default", "cpu"], {}],
                }
            },
            "input_order": {"required": ["clip_name", "type", "device"]},
            "output": ["CLIP"],
            "output_name": ["CLIP"],
        },
        "VAELoader": {
            "input": {"required": {"vae_name": [["qwen_image_vae.safetensors"], {}]}},
            "input_order": {"required": ["vae_name"]},
            "output": ["VAE"],
            "output_name": ["VAE"],
        },
        "OpenAIChatCompletion": {
            "input": {
                "required": {
                    "system_prompt": ["STRING", {"multiline": True, "default": "sys"}],
                    "pre_prompt": ["STRING", {"multiline": True, "default": "pre"}],
                    "text_prompt": ["STRING", {"multiline": True, "forceInput": True}],
                    "endpoint": ["STRING", {"default": "http://localhost:8080/v1"}],
                    "api_key": ["STRING", {"default": "123456"}],
                    "model": ["STRING", {"default": "qwen3"}],
                    "sleep": ["INT", {"default": 0}],
                    "use_temperature": ["BOOLEAN", {"default": False}],
                    "temperature": ["FLOAT", {"default": 1.0}],
                    "use_seed": ["BOOLEAN", {"default": True}],
                    "seed": ["INT", {"default": 0, "control_after_generate": True}],
                    "use_max_tokens": ["BOOLEAN", {"default": True}],
                    "max_tokens": ["INT", {"default": 2048}],
                    "strip_reasoning": ["BOOLEAN", {"default": True}],
                    "reasoning_tag_open": ["STRING", {"default": "<think>"}],
                    "reasoning_tag_close": ["STRING", {"default": "</think>"}],
                },
                "optional": {"image": ["IMAGE"]},
            },
            "input_order": {
                "required": [
                    "system_prompt", "pre_prompt", "text_prompt", "endpoint", "api_key",
                    "model", "sleep", "use_temperature", "temperature", "use_seed", "seed",
                    "use_max_tokens", "max_tokens", "strip_reasoning",
                    "reasoning_tag_open", "reasoning_tag_close",
                ],
                "optional": ["image"],
            },
            "output": ["STRING", "STRING"],
            "output_name": ["Text", "Reasoning"],
        },
        "PrimitiveStringMultiline": {
            "input": {"required": {"value": ["STRING", {"multiline": True}]}},
            "input_order": {"required": ["value"]},
            "output": ["STRING"],
            "output_name": ["STRING"],
        },
        "CLIPTextEncode": {
            "input": {
                "required": {
                    "text": ["STRING", {"multiline": True}],
                    "clip": ["CLIP", {}],
                }
            },
            "input_order": {"required": ["text", "clip"]},
            "output": ["CONDITIONING"],
            "output_name": ["CONDITIONING"],
        },
        "EmptyLatentImage": {
            "input": {
                "required": {
                    "width": ["INT", {"default": 512}],
                    "height": ["INT", {"default": 512}],
                    "batch_size": ["INT", {"default": 1}],
                }
            },
            "input_order": {"required": ["width", "height", "batch_size"]},
            "output": ["LATENT"],
            "output_name": ["LATENT"],
        },
        "KSampler": {
            "input": {
                "required": {
                    "model": ["MODEL", {}],
                    "seed": ["INT", {"default": 0, "control_after_generate": True}],
                    "steps": ["INT", {"default": 20}],
                    "cfg": ["FLOAT", {"default": 8.0}],
                    "sampler_name": [["euler", "dpmpp_2m"], {}],
                    "scheduler": [["simple", "normal"], {}],
                    "positive": ["CONDITIONING", {}],
                    "negative": ["CONDITIONING", {}],
                    "latent_image": ["LATENT", {}],
                    "denoise": ["FLOAT", {"default": 1.0}],
                }
            },
            "input_order": {
                "required": [
                    "model", "seed", "steps", "cfg", "sampler_name", "scheduler",
                    "positive", "negative", "latent_image", "denoise",
                ]
            },
            "output": ["LATENT"],
            "output_name": ["LATENT"],
        },
        "FaceDetailer": {
            "input": {
                "required": {
                    "image": ["IMAGE", {}],
                    "model": ["MODEL", {}],
                    "clip": ["CLIP", {}],
                    "vae": ["VAE", {}],
                    "guide_size": ["FLOAT", {"default": 512.0}],
                    "seed": ["INT", {"default": 0}],
                    "positive": ["CONDITIONING", {}],
                    "negative": ["CONDITIONING", {}],
                    "bbox_detector": ["BBOX_DETECTOR", {}],
                },
                "optional": {
                    "sam_model_opt": ["SAM_MODEL", {}],
                    "tiled_encode": ["BOOLEAN", {"default": False}],
                },
            },
            "input_order": {
                "required": [
                    "image", "model", "clip", "vae", "guide_size", "seed",
                    "positive", "negative", "bbox_detector",
                ],
                "optional": ["sam_model_opt", "tiled_encode"],
            },
            "output": ["IMAGE", "IMAGE"],
            "output_name": ["image", "cropped_refined"],
        },
        "VAEDecode": {
            "input": {"required": {"samples": ["LATENT", {}], "vae": ["VAE", {}]}},
            "input_order": {"required": ["samples", "vae"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
        },
        "SaveImage": {
            "input": {
                "required": {
                    "images": ["IMAGE", {}],
                    "filename_prefix": ["STRING", {"default": "ComfyUI"}],
                }
            },
            "input_order": {"required": ["images", "filename_prefix"]},
            "output": [],
            "output_name": [],
        },
    }


def _sample_api_prompt() -> dict[str, Any]:
    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "flux2_dev_fp8.safetensors", "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen_3_06b_base.safetensors",
                "type": "stable_diffusion",
                "device": "default",
            },
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "28": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "高山湖泊日出"}},
        "30": {
            "class_type": "OpenAIChatCompletion",
            "inputs": {
                "system_prompt": "sys",
                "pre_prompt": "pre",
                "text_prompt": ["28", 0],
                "endpoint": "http://127.0.0.1:8190/v1",
                "api_key": "local-dev-key",
                "model": "qwen3-30b-a3b-instruct",
                "sleep": 0,
                "use_temperature": True,
                "temperature": 0.72,
                "use_seed": True,
                "seed": 42,
                "use_max_tokens": True,
                "max_tokens": 320,
                "strip_reasoning": True,
                "reasoning_tag_open": "<think>",
                "reasoning_tag_close": "</think>",
            },
            "_meta": {"title": "30B Director"},
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ["30", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "lowres"}},
        "8": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 832, "height": 1216, "batch_size": 1},
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["8", 0],
                "seed": 42,
                "steps": 10,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {
            "class_type": "SaveImage",
            "inputs": {"images": ["10", 0], "filename_prefix": "StudioRender"},
        },
    }


def test_sanitize_comfy_workflow_filename() -> None:
    assert sanitize_comfy_workflow_filename("Flux2 极速生图 (10步)") == "Flux2 极速生图 (10步).json"  # noqa: E501
    assert sanitize_comfy_workflow_filename("../../bad:name*?.json") == "bad name.json"
    assert sanitize_comfy_workflow_filename("   ...  ", fallback_stem="wf_123") == "wf_123.json"


def test_convert_api_prompt_to_ui_workflow_widgets_links_and_optional_sockets() -> None:
    obj_info = _sample_object_info()
    prompt = _sample_api_prompt()
    prompt["12"] = {
        "class_type": "FaceDetailer",
        "inputs": {
            "image": ["10", 0],
            "model": ["1", 0],
            "clip": ["2", 0],
            "vae": ["3", 0],
            "guide_size": 512.0,
            "seed": 77,
            "positive": ["6", 0],
            "negative": ["7", 0],
            "bbox_detector": ["999", 0],
        },
    }
    prompt["999"] = {"class_type": "MissingCustomDetector", "inputs": {"model_name": "face.pt"}}
    prompt["1000"] = {
        "class_type": "MissingCustomSampler",
        "inputs": {"seed": 20261202, "steps": 10, "cfg": 1.0, "sampler_name": "euler"},
    }

    res = convert_api_prompt_to_ui_workflow(prompt, obj_info)
    assert res.node_count == 14
    assert res.missing_nodes == ["MissingCustomDetector", "MissingCustomSampler"]
    wf = res.workflow_json
    assert wf["version"] == 0.4
    nodes = {n["id"]: n for n in wf["nodes"]}
    assert nodes[1000]["widgets_values"] == [20261202, "fixed", 10, 1.0, "euler"]

    # OpenAIChatCompletion (#30): forceInput text_prompt + image optional socket; 16 widgets_values
    n30 = nodes[30]
    assert n30["title"] == "30B Director"
    assert [i["name"] for i in n30["inputs"]] == ["text_prompt", "image"]
    assert n30["inputs"][1]["shape"] == 7
    assert len(n30["widgets_values"]) == 16
    assert n30["widgets_values"][2] == "http://127.0.0.1:8190/v1"
    assert n30["widgets_values"][9:11] == [42, "fixed"]

    # CLIPTextEncode (#6): text is widget-turned-input (`widget: {"name": "text"}`)
    n6 = nodes[6]
    assert len(n6["widgets_values"]) == 1
    assert {i["name"]: i.get("widget") for i in n6["inputs"]} == {
        "text": {"name": "text"},
        "clip": None,
    }

    # KSampler (#9): seed + control_after_generate
    assert nodes[9]["widgets_values"] == [42, "fixed", 10, 1.0, "euler", "simple", 1.0]

    # FaceDetailer (#12): implicit seed adds "fixed", optional socket has shape=7
    n12 = nodes[12]
    assert n12["widgets_values"] == [512.0, 77, "fixed", False]
    sam_in = next(i for i in n12["inputs"] if i["name"] == "sam_model_opt")
    assert sam_in["shape"] == 7 and sam_in["link"] is None

    # Every link entry matches node inputs & outputs
    link_map = {lk[0]: lk for lk in wf["links"]}
    assert len(link_map) == res.link_count
    for nd in wf["nodes"]:
        for slot_idx, inp in enumerate(nd["inputs"]):
            if (lid := inp["link"]) is not None:
                lk = link_map[lid]
                assert lk[3] == nd["id"] and lk[4] == slot_idx


@pytest.mark.asyncio
async def test_push_to_comfyui_route_success_conflicts_and_auth(
    isolated_data_dir: Path, app_factory: Any
) -> None:
    saved: dict[str, bytes] = {}
    obj_info = _sample_object_info()

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/object_info":
            return httpx.Response(200, json=obj_info)
        if request.method == "POST" and path.startswith("/api/userdata/"):
            raw_file = urllib.parse.unquote(path.removeprefix("/api/userdata/"))
            overwrite = request.url.params.get("overwrite", "true") != "false"
            if not overwrite and raw_file in saved:
                return httpx.Response(409, text="File already exists")
            saved[raw_file] = request.content
            return httpx.Response(200, json={"path": raw_file, "size": len(request.content)})
        return httpx.Response(404, json={"error": "not found"})

    app = app_factory(
        settings=make_settings(isolated_data_dir),
        deps={"comfy_transport": httpx.MockTransport(_handler)},
    )
    async with app.router.lifespan_context(app):
        rt_id = await seed_ready_runtime(
            app.state.db, runtime_id="rt_push_ok", comfy_port=39205
        )
        rt_off = await seed_ready_runtime(
            app.state.db, runtime_id="rt_push_off", comfy_port=39206, status="stopped"
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            await login_admin(client)
            # Create a custom workflow with custom_comfy_api + param_bindings
            create_res = await client.post(
                "/api/admin/workflows",
                json={
                    "name": "Flux2 测试推送",
                    "category": "comfy_api",
                    "spec": {
                        "nodes": [
                            {
                                "id": "in_txt",
                                "type": "input_text",
                                "label": "提示词",
                                "position": {"x": 40, "y": 100},
                                "params": {"input_key": "prompt"},
                            },
                            {
                                "id": "comfy_node",
                                "type": "custom_comfy_api",
                                "label": "Flux2-Dev",
                                "position": {"x": 340, "y": 100},
                                "comfy_workflow_json": _sample_api_prompt(),
                                "param_bindings": {
                                    "28.value": "{{inputs.prompt}}",
                                    "8.width": "{{inputs.width}}",
                                    "9.seed": "{{inputs.seed}}",
                                },
                            },
                            {
                                "id": "out",
                                "type": "output",
                                "label": "输出",
                                "position": {"x": 640, "y": 100},
                            },
                        ],
                        "edges": [
                            {"id": "e1", "source": "in_txt", "target": "comfy_node"},
                            {"id": "e2", "source": "comfy_node", "target": "out"},
                        ],
                        "inputs": [
                            {"key": "prompt", "label": "提示词", "type": "text", "default": "默认"},
                            {"key": "width", "label": "宽度", "type": "number", "default": 832},
                            {"key": "seed", "label": "种子", "type": "number", "default": 123},
                        ],
                    },
                },
            )
            assert create_res.status_code == 201, create_res.text
            wf_id = create_res.json()["id"]

            # 1. Success push with parameter binding applied
            res = await client.post(
                f"/api/admin/workflows/{wf_id}/push-to-comfyui",
                json={
                    "runtime_id": rt_id,
                    "filename": "My_Flux_Test",
                    "overwrite": True,
                    "apply_inputs": True,
                    "inputs": {"prompt": "星空下的少女", "width": 1024, "seed": 9999},
                },
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["filename"] == "My_Flux_Test.json"
            assert body["workflow_path"] == "workflows/My_Flux_Test.json"
            assert body["node_count"] == 11
            assert "workflows/My_Flux_Test.json" in saved
            pushed = json.loads(saved["workflows/My_Flux_Test.json"].decode("utf-8"))
            pushed_nodes = {n["id"]: n for n in pushed["nodes"]}
            assert pushed_nodes[28]["widgets_values"] == ["星空下的少女"]
            assert pushed_nodes[8]["widgets_values"][0] == 1024
            assert pushed_nodes[9]["widgets_values"][:2] == [9999, "fixed"]

            # 2. Conflict when overwrite=False on existing file
            res_dup = await client.post(
                f"/api/admin/workflows/{wf_id}/push-to-comfyui",
                json={"runtime_id": rt_id, "filename": "My_Flux_Test", "overwrite": False},
            )
            assert res_dup.status_code == 409
            assert res_dup.json()["error"]["code"] == "workflow_already_exists"

            # 3. Offline runtime -> 503
            res_off = await client.post(
                f"/api/admin/workflows/{wf_id}/push-to-comfyui",
                json={"runtime_id": rt_off},
            )
            assert res_off.status_code == 503
            assert res_off.json()["error"]["code"] == "comfyui_not_ready"

            # 4. Non-comfy workflow -> 400 no_comfy_api_node
            res_plain = await client.post(
                "/api/admin/workflows/tpl-t2i-compare/push-to-comfyui",
                json={"runtime_id": rt_id},
            )
            assert res_plain.status_code == 400
            assert res_plain.json()["error"]["code"] == "no_comfy_api_node"

            # 5. Viewer role -> 403
            u_res = await client.post(
                "/api/admin/users",
                json={
                    "username": "viewer1",
                    "password": "viewer-password-1234",
                    "role": "viewer",
                },
            )
            assert u_res.status_code == 201
            async with login_as(app, "viewer1", "viewer-password-1234") as vc:
                res_v = await vc.post(
                    f"/api/admin/workflows/{wf_id}/push-to-comfyui",
                    json={"runtime_id": rt_id},
                )
                assert res_v.status_code == 403
