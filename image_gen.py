#!/usr/bin/env python3
# Copyright 2024 Marc-Antoine Ruel. All rights reserved.
# Use of this source code is governed under the Apache License, Version 2.0
# that can be found in the LICENSE file.

"""Runs Segmind SSD-1B with the LCM LoRA to generate images."""

import argparse
import base64
import datetime
import http.server
import io
import json
import logging
import os
import sys
import threading
import time

import diffusers
import huggingface_hub
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE in ("cuda", "mps") else torch.float32


def get_generator(seed):
    """Returns a deterministic random number generator."""
    if DEVICE in ("cuda", "mps"):
        return torch.Generator(DEVICE).manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def load_sd3():
    """Returns Stable Diffusion 3 Medium. Requires authentication to Hugging
    Face."""
    return diffusers.StableDiffusion3Pipeline.from_pretrained(
        "stabilityai/stable-diffusion-3-medium-diffusers", torch_dtype=torch.float16
    )


def load_sdxl_lcm_lora():
    """Loads Stable Diffusion 1.0 XL with LCM LoRa."""
    pipe = diffusers.DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", variant="fp16")
    pipe.load_lora_weights("latent-consistency/lcm-lora-sdxl")
    pipe.scheduler = diffusers.LCMScheduler.from_config(pipe.scheduler.config)
    return pipe


def load_segmind_ssd_1b_lcm_lora():
    """Returns Segmind SSD 1B with LCM LoRa."""
    pipe = diffusers.DiffusionPipeline.from_pretrained("segmind/SSD-1B")
    pipe.load_lora_weights("latent-consistency/lcm-lora-ssd-1b")
    pipe.scheduler = diffusers.LCMScheduler.from_config(pipe.scheduler.config)
    return pipe


class Handler(http.server.BaseHTTPRequestHandler):
    _pipe = None

    # See https://huggingface.co/segmind/SSD-1B
    # 1:1 Square:
    # _width = 1024
    # _height = 1024
    # 9:7:
    # _width = 1152
    # _height = 896
    # 19:13:
    _width = 1216
    _height = 832
    # 7:4 (which is close to 16:9):
    # _width = 1344
    # _height = 768

    def do_POST(self):
        try:
            logging.info("Got request %s", self.path)
            if self.path == "/api/generate":
                self.on_generate()
            elif self.path == "/api/quit":
                self.on_quit()
            else:
                self.send_error(404)
        except Exception as e:
            self.send_error(500)
            print(str(e), file=sys.stderr)

    def reply_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("ascii"))

    def on_quit(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.reply_json({"error": {"message": "invalid Content-Length"}}, status=400)
            return
        if not 0 <= content_length <= 1048576:
            self.reply_json({"error": {"message": "request body must be at most 1 MiB"}}, status=400)
            return
        # Closing a socket with unread request data can reset the response on macOS.
        self.rfile.read(content_length)
        self.reply_json({"quitting": True})
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def on_generate(self):
        start = time.time()
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.reply_json({"error": {"message": "invalid Content-Length"}}, status=400)
            return
        if not 0 < content_length <= 1048576:
            self.reply_json({"error": {"message": "request body must be between 1 byte and 1 MiB"}}, status=400)
            return
        post_data = self.rfile.read(content_length)
        try:
            data = json.loads(post_data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.reply_json({"error": "invalid JSON"}, status=400)
            return
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("message"), str)
            or type(data.get("steps")) is not int
            or type(data.get("seed")) is not int
            or data["steps"] <= 0
        ):
            self.reply_json({"error": "expected message, positive steps, and seed"}, status=400)
            return
        # TODO: Structured format and verifications.
        prompt = data["message"]
        # Use 8 for Segmind + LCM Lora, 25 to 40 otherwise.
        steps = data["steps"]
        seed = data["seed"]
        img = self.gen_image(prompt, steps, seed)
        d = io.BytesIO()
        img.save(d, format="png")
        resp = {
            "image": base64.b64encode(d.getvalue()).decode(),
        }
        self.reply_json(resp)
        logging.info(f"Generated image for {prompt} in {time.time() - start:.1f}s")

    @classmethod
    def gen_image(cls, prompt, steps, seed):
        img = cls._pipe(
            prompt=prompt,
            # Ned is not used when guidance_scale is 1.0.
            # negative_prompt=cls._neg,
            num_inference_steps=steps,
            generator=get_generator(seed),
            # Use 1.0 when using Segmind + LCM LoRA, 9.0 for Segmind raw, 7.0 for SD3.
            guidance_scale=1.0,
            width=cls._width,
            height=cls._height,
        ).images[0]
        return img


def exit_on_stdin_eof() -> None:
    # EOF ends the server even if only the uv launcher is killed.
    sys.stdin.buffer.read()
    os._exit(0)


def serve(httpd: http.server.HTTPServer, control) -> None:
    """Writes the readiness line to control and serves until stdin closes."""
    host, port = httpd.server_address[:2]
    threading.Thread(target=exit_on_stdin_eof, daemon=True).start()
    control.write(json.dumps({"url": f"http://{host}:{port}"}) + "\n")
    control.flush()
    logging.info("Started server on %s:%d", host, port)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--token",
        help="Token to fetch from Hugging Face. Create a read token at https://huggingface.co/settings/tokens",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on. Use 0.0.0.0 to listen on all IPs")
    parser.add_argument("--port", default=0, type=int, help="Port to listen on; 0 selects a free port")
    parser.add_argument("--prompt", help="Generate one image into the current directory and exit")
    args = parser.parse_args()
    # Stdout carries only the readiness line; libraries may print.
    control = sys.stdout
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO)

    if args.token:
        # Needed to retrieve SD3.
        huggingface_hub.login(token=args.token)
    if DEVICE == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    Handler._pipe = load_segmind_ssd_1b_lcm_lora().to(DEVICE, dtype=DTYPE)
    logging.info("Model loaded using %s", DEVICE)

    if args.prompt:
        start = time.time()
        logging.info(f"Generating image for {args.prompt}")
        img = Handler.gen_image(args.prompt, 25, 1)
        name = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S") + ".png"
        logging.info(f"Generated image for {args.prompt} in {time.time() - start:.1f}s; saving as {name}")
        img.save(name)
        return 0

    serve(http.server.HTTPServer((args.host, args.port), Handler), control)
    return 0


if __name__ == "__main__":
    sys.exit(main())
