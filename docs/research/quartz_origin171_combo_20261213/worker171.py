"""Origin171 GPU worker extension supporting arbitrary Reader checkpoints (Origin169 & Origin171 fit171_*.pt)."""

from pathlib import Path
import torch

from common171 import CKPT_SMALL, CKPT_WIDE, digest
from model168 import make
from training169 import Reader, relative
from worker170 import DeployWide170, SocketGpuServer170, Worker170, load_checkpoint


class DeployReader171(Reader):
    """Deployment wrapper for any Reader(moment in {0, 1, 2}) checkpoint returning {'logits', 'value', 'capsules'}."""

    def forward(self, b):
        r = self.core(b)
        c = r["capsules"]
        if self.moment == 0:
            return r
        mu0 = c.mean(1)
        feat = (
            mu0 / (mu0.abs().mean(-1, keepdim=True) + 1e-8)
            if self.moment == 2
            else relative(c)
        )
        r["value"] = self.core.val_head(
            torch.cat([mu0 + self.delta(feat), b["G"]], 1)
        ).squeeze(-1)
        return r


def load_checkpoint_file(path: Path):
    """Load any frozen Origin168 small, Origin169 wide, or Origin171 fit171_*.pt checkpoint onto CUDA."""
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = Path(path)
    sha = digest(p)
    key = int(sha[:16], 16)
    obj = torch.load(p, weights_only=True, map_location="cuda")
    if isinstance(obj, dict) and "model_state_dict" in obj and "cfg" in obj:
        moment = int(obj["cfg"].get("moment", 0))
        net = DeployReader171(moment).cuda()
        net.load_state_dict(obj["model_state_dict"])
    else:
        net = make(True)
        net.load_state_dict(obj)
    net.eval()
    return net, sha, key
