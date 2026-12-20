`xpolicylab_openwam_deploy.py` is an unmodified copy of
`policy/OpenWAM/deploy.py` from XPolicyLab commit
`a768326d05f68d421542636e6467bea7ef6bbe42`.
Its SHA-256 is
`a114b1f8168b3c170d2f20389cca63de6e9ef413b12a859e8129923c031cf685`.
It is included only to test the generated adapter against XPolicyLab's actual
`eval_one_episode` call sequence without a simulator or model server.
XPolicyLab is licensed under Apache-2.0; see `XPolicyLab-LICENSE`.

`xpolicylab_openwam_setup_eval_policy_server.sh` is an unmodified copy of
`policy/OpenWAM/setup_eval_policy_server.sh` from XPolicyLab commit
`fa431ecd893ee706883e64fe5fe1464ec8cd928d` (the campaign pin).
Its SHA-256 is
`9a2d12e74bcf93eed9f6226ac1e30e96ec2ec55e972c1cff0de47bdb7a314e27`.
It is run with stub Python and utility scripts to test which OpenWAM source root
and deploy config each installed adapter's launcher hands the Model.

`libero_pro/libero_suite_task_map.py` is an extract of
`libero/libero/benchmark/libero_suite_task_map.py` from LIBERO-PRO
(Zxy-MLlab/LIBERO-PRO) commit `eafdb809426b13153aa1e4c42d6601844217dfec`
(the campaign pin, `PIN_LIBERO_PRO`). The full file's SHA-256 is
`0feec8499da91e25a134273b6624ffa7adb9c6dc7da23f8cb5e3cd8998d1c80f`; the extract
keeps its 24 entries for the four base suites and their 20 perturbed suites, task
names verbatim and in upstream order, and leaves the other suites out.
`select_libero_pro_panel50.py` checks the suites it reads by content, so
`test_libero_pro.py` regenerates the committed LIBERO-Pro panel from this extract
and compiles against it. LIBERO-PRO is MIT licensed (Copyright (c) 2023 Lifelong
Robot Learning).

`xpolicylab_openwam_model.py` is an unmodified copy of `policy/OpenWAM/model.py`
from XPolicyLab commit `fa431ecd893ee706883e64fe5fe1464ec8cd928d` (the campaign
pin). Its SHA-256 is
`70f3699eddbea45b01360cf4e7bc5a6c4ff9672e3cb38e6fb7d2da2b5d9220f4`.
`test_shared_robodojo.py` runs it over stub XPolicyLab utilities, a stub OpenWAM
package and a fake engine, to check that the shared-serving adapter
(`oeh_policy.openwam_protocol.remote_xpolicylab_model`) returns exactly the
actions the official adapter returns in process.

`ebench/` holds unmodified copies of the XPolicyLab `fa431ecd893ee706883e64fe5fe1464ec8cd928d` OpenWAM files the
EBench campaign path executes (the released EBench bridge and its imports, Apache-2.0), each listed with its SHA-256
in `ebench/MANIFEST.json`. GenManip and genmanip-client publish no license, so none of their files is copied:
`ebench_fixture.py` writes stand-ins that speak their pinned wire instead. See `ebench/README.md`.
