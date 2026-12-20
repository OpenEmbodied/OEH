## Chunk judgement

Every answer carries `judgement`, your judgement of the current fresh proposal on the current observation. Answer
each field separately; they are different questions.

- `risk_before`: before execution, how likely this proposal is to cause an error: `low`, `medium` or `high`.
- `error_after`: whether you expect the task to be in error after this proposal runs as proposed (wrong object, grasp
  missing the object, object released before it is in place, wrong placement, end effector off the object, no
  effective motion, repeating the same motion, motion that undoes finished work). An error is not yet a reason to
  step in.
- `recoverable`: if `error_after`, whether the base policy would get out of that error by itself on its later
  proposals, without anyone intervening (`yes` or `no`); `not_applicable` exactly when `error_after` is false.
- `intervene`: whether this moment needs intervention beyond the base policy. An error it recovers from alone does
  not; answer true only when you expect no recovery without help.
- `error_type`: the error you expect, `none` exactly when `error_after` is false.
- `reason`: one or two sentences naming the observed fact behind these answers.

Base these on what you can observe now; never claim hidden evaluator state.
