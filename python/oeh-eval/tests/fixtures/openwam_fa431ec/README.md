Unmodified copies of the OpenWAM LIBERO/LIBERO-Plus evaluation loop vendored in
XPolicyLab commit `fa431ecd893ee706883e64fe5fe1464ec8cd928d`
(`policy/OpenWAM/OpenWAM/`, the campaign's pinned OpenWAM source). Their sha256
values are `oeh_eval.libero.PINNED_LOOP_SHA256`; `configs/deploy.yaml` is
`a26d2087f02950f3d21f7af629cbf5a421d759359bab9b70962c8650e1235246`.

They exist only so the LIBERO campaign tests run the real official
`single_eval.py` (and its `OpenWAMLiberoPolicy`, payload helpers, WebSocket
transport and EEF10 -> OSC7 conversion) against stub `libero` and fake
OpenWAM-server fixtures (`../libero_fakes/`), without a simulator, GPU or model.
OpenWAM is licensed under Apache-2.0; see `OpenWAM-LICENSE`.
