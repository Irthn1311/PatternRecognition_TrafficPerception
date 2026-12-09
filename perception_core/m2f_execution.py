"""Optional detector-forward execution policies over the frozen M2-F adapters."""

import torch

POLICIES = {
    "fp32": "FP32",
    "fp32-channels-last": "FP32",
    "fp16-forward": "FP16 detector forward / FP32 decode, NMS and ROI",
}
DETECTORS = ("general", "sign_det", "light_det")


class DetectorForward(torch.nn.Module):
    def __init__(self, model, policy):
        super().__init__()
        self.policy = policy
        self.model = model
        if policy == "fp32-channels-last":
            self.model.to(memory_format=torch.channels_last)

    def forward(self, batch):
        if self.policy == "fp32-channels-last":
            return self.model(batch.contiguous(memory_format=torch.channels_last))
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            predictions = self.model(batch)
        # Re-enter the frozen FP32 decode with FP32 logits and regressions.
        return {level: tuple(t.float() for t in outputs) for level, outputs in predictions.items()}


def configure(engine, policy, *, detectors=DETECTORS):
    if policy not in POLICIES or (policy != "fp32" and engine.device != "cuda"):
        raise ValueError("M2-F execution policy is unavailable on the selected device")
    if policy != "fp32":
        for name in detectors:
            adapter = getattr(engine, name)
            adapter.model = DetectorForward(adapter.model, policy).eval()
    return {"backend": "pytorch", "policy": policy, "version": str(torch.__version__),
            "precision": POLICIES[policy]}
