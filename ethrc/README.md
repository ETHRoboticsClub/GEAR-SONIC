# ETHRC bundles

`SonicPolicy` manifests (`apiVersion: policy.ethrobotics.ch/v1`) that run NVIDIA's
released SONIC networks on the ETHRC controls stack (`docs/sonic.md` and
`docs/policy-manifests.md` there). A manifest names the release's files by
their paths on Hugging Face and binds them by SHA-256; the networks are never
copied or modified. A robot installs a bundle by downloading the release files
at the pinned revision and placing the manifest beside them.

| Bundle | Robot | Release |
|---|---|---|
| `g1/sonic_v1_1/policy.yaml` | Unitree G1 29-DoF | `nvidia/GEAR-SONIC` `sonic_v1_1`, planner V2 |
| `g1/low_latency/policy.yaml` | Unitree G1 29-DoF | `nvidia/GEAR-SONIC` `low_latency` (4-frame SMPL lookahead), planner V2 |

The G1 manifests are generated from `policy_parameters.hpp`, which holds the joint
order, default pose, action scales and gains the release does not carry, and from the
training config's VR three-point terms (below):

```sh
python ethrc/g1_sonic_bundle.py
python ethrc/g1_sonic_bundle.py --check
```

Each manifest lists the robots it runs on under `spec.embodiments`, as
the controls stack's embodiment selectors. The G1 bundles declare `cn.unitree.g1`,
which covers every G1 embodiment (rubber hands or Dex3): the networks read the 29
body joints they share. A change to a G1 description therefore needs no new
manifest. To bind a bundle to one model revision, give the selector that model's
URDF SHA-256 prefix (`cn.unitree.g1@<hex>`) in the generator's `EMBODIMENTS`.

Each manifest also names the latent space its decoder takes tokens of in place of
its encoder's (`spec.references.latent.spaceId`), so a task policy such as a VLA
can stream motion tokens into it. Every checkpoint is its own space: `sonic_v1_1`
is `sonic.nvidia.com/v1.1`, `low_latency` is `low-latency.sonic.nvidia.com/v1`.
The controls stack defines each space's token width and bound
(`ethrc_control_contract.latent_spaces`) and refuses a name it does not know.

The three-point port says where its points are on the robot
(`spec.references.threePoint.points`): the anchor body, and each of the left wrist, right
wrist and head as a fixed offset from a body in that body's frame, as the release was
trained (`gear_sonic/config/manager_env/commands/terms/motion.yaml`: `anchor_body`,
`vr_3point_body`, `vr_3point_body_offset`). VR teleop does not need them; a controls
source that starts from the robot's own pose, such as an LLM task policy streaming wrist
targets, measures exactly these points and refuses a bundle without them.

Each planner mode (`spec.networks.planner.modes`, a list of named modes) names the
one gait, posture or skill term it provides, from the controls stack's vocabulary:
`idle` is `posture: stand`, `slow_walk` and `walk` are the gaits of the same name,
`squat` is `posture: squat`. The G1 is not offered `run`.
Whether a SONIC teleop source can drive a bundle follows from its contract (planner
commands and SMPL poses), so the manifest carries no `teleop:` flag.
