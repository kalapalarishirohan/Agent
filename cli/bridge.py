"""Minimal PyTorch YUGMA neural worker for the Rust orchestrator."""

import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from model.generate import LocalNeuralEngine


def _escape_field(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def main() -> None:
    neural = LocalNeuralEngine()
    params = neural.model.parameter_count()
    steps = neural.training_steps
    loss = neural.last_loss if neural.last_loss is not None else 0.0

    sys.stdout.write(f"READY\t{params}\t{steps}\t{loss}\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except Exception as exc:
            sys.stdout.write(f"ERR\t{_escape_field(f'Invalid payload: {exc}')}\n")
            sys.stdout.flush()
            continue

        cmd = payload.get("cmd", "infer")
        if cmd == "exit":
            break

        message = str(payload.get("message") or "").strip()
        effort = str(payload.get("effort") or "Medium")
        context = payload.get("context") or []
        memories = [str(m) for m in (payload.get("memories") or [])]

        if cmd == "status":
            message = "model status"
        elif cmd == "train":
            message = f"learn: {message}"

        content, meta = neural.generate_reply(
            message=message,
            context=context,
            memories=memories,
            effort=effort,
        )

        provider = str(meta.get("provider") or "YUGMA:pytorch-transformer")
        resp_params = str(meta.get("params") or neural.model.parameter_count())
        entropy = str(meta.get("entropy") or "")
        resp_loss = str(meta.get("loss") or (neural.last_loss or ""))

        sys.stdout.write(
            "\t".join(
                [
                    "REPLY",
                    _escape_field(provider),
                    _escape_field(resp_params),
                    _escape_field(entropy),
                    _escape_field(resp_loss),
                    _escape_field(content),
                ]
            )
            + "\n"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
