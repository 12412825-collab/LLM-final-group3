"""FP32 AdamW masters for a mixed BF16/FP32 forward model, including exact resume."""
import torch


class FP32MasterAdamW:
    version = "fp32-master-adamw-v1"

    def __init__(self, named_parameters, *, allow_native_transition=False, lr=1e-5):
        items = [(name, p) for name, p in named_parameters if p.requires_grad]
        self.names = [name for name, _ in items]
        self.model_params = [p for _, p in items]
        self.masters = [torch.nn.Parameter(p.detach().to(torch.float32, copy=True))
                        for p in self.model_params]
        self.optimizer = torch.optim.AdamW(self.masters, lr=lr)
        self.allow_native_transition = allow_native_transition

    @property
    def state(self):
        return self.optimizer.state

    def zero_grad(self, set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.model_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def project(self):
        for p, master in zip(self.model_params, self.masters, strict=True):
            p.copy_(master)

    @torch.no_grad()
    def step(self, *, project=True):
        for p, master in zip(self.model_params, self.masters, strict=True):
            master.grad = None if p.grad is None else p.grad.detach().float()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if project:
            self.project()

    def state_dict(self):
        result = self.optimizer.state_dict()
        result.update(precision=self.version, parameter_names=self.names,
                      master_weights=[p.detach() for p in self.masters])
        return result

    @torch.no_grad()
    def load_state_dict(self, state):
        precision = state.get("precision")
        if precision is None:
            if not self.allow_native_transition:
                raise ValueError("Explicit native BF16 to FP32-master transition required")
        elif precision == self.version:
            if self.names != state["parameter_names"]:
                raise ValueError("Master parameter ordering disagrees with the checkpoint")
            for p, master, saved in zip(self.model_params, self.masters, state["master_weights"], strict=True):
                if saved.shape != p.shape or saved.dtype != torch.float32:
                    raise ValueError("FP32 master tensor shape or dtype mismatch")
                master.copy_(saved)
                if not torch.equal(p, master.to(p.dtype)):
                    raise ValueError("Reloaded forward weights differ from stored FP32 master projection")
        else:
            raise ValueError(f"Unsupported optimizer checkpoint precision {precision}")
        self.optimizer.load_state_dict({k: state[k] for k in ("state", "param_groups")})
        for p, entry in self.state.items():
            # AdamW's ordinary step scalar stays on CPU and PyTorch may preserve
            # its storage across two load_state_dict calls on the same object.
            entry["step"] = entry["step"].clone()
            for key in ("exp_avg", "exp_avg_sq"):
                if entry[key].dtype != torch.float32 or p.shape != entry[key].shape:
                    raise ValueError("AdamW FP32 state was not restored")
