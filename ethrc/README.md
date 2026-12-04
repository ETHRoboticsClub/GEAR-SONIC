# ETHRC bundles

`sonic/v1` manifests that run NVIDIA's released SONIC networks on the ETHRC
controls stack (`docs/sonic.md` there). A manifest names the release's files by
their paths on Hugging Face and binds them by SHA-256; the networks are never
copied or modified. A robot installs a bundle by downloading the release files
at the pinned revision and placing the manifest beside them.

| Bundle | Robot | Release |
|---|---|---|
| `g1/sonic_v1_1/sonic.yaml` | Unitree G1 29-DoF | `nvidia/GEAR-SONIC` `sonic_v1_1`, planner V2 |
| `g1/low_latency/sonic.yaml` | Unitree G1 29-DoF | `nvidia/GEAR-SONIC` `low_latency` (4-frame SMPL lookahead), planner V2 |

The G1 manifests are generated from `policy_parameters.hpp`, which holds the joint
order, default pose, action scales and gains the release does not carry:

```sh
python ethrc/g1_sonic_bundle.py
python ethrc/g1_sonic_bundle.py --check
```

Each manifest lists the robots it runs on under `robot_identity.embodiments`, as
the controls stack's embodiment selectors. The G1 bundles declare `cn.unitree.g1`,
which covers every G1 embodiment (rubber hands or Dex3): the networks read the 29
body joints they share. A change to a G1 description therefore needs no new
manifest. To bind a bundle to one model revision, give the selector that model's
URDF SHA-256 prefix (`cn.unitree.g1@<hex>`) in the generator's `EMBODIMENTS`.

Each manifest also names the latent space its decoder takes tokens of in place of
its encoder's (`latent_reference`), so a task policy such as a VLA can stream motion
tokens into it. Every checkpoint is its own space: `sonic_v1_1` is
`com.nvidia.sonic/v1.1`, `low_latency` is `com.nvidia.sonic.low_latency/v1`. The
controls stack defines each space's token width and bound
(`ethrc_control_contract.latent_spaces`) and refuses a name it does not know.

`smpl_fk_origin_m` is generated from the rest pelvis `J[0]` in the versioned
`human_joints_info.pkl` asset; the generated header records its SHA-256. It is
the training FK origin in metres, before inverse root rotation. Controls API
poses are pelvis-relative, so its observation adapter restores this origin for
each frame. Both release variants require the field. Update Controls' manifest
revision and digest locks together with the consumer and reinstall the bundles;
older installed manifests are rejected with a reinstall diagnostic.
