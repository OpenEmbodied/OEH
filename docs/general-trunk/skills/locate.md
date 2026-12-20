# locate

## Name and family
`api.locate(text, cameras=None)`: where the cameras see what `text` names. Family F1 (perception and localization).

## When to use
A program needs a position, or a check, for something the model can name in words: before approaching it, after
releasing it, or to see whether it is where the plan needs it.

## Arguments
`text`: the model's own words for the thing, written at run time from the task description and the views (no label
list exists). `cameras`: optional list of camera names; all three by default.

## Observable return
`{views: {camera: {found, score, center_px, box_px, area_px, candidates, ray}}, position, position_from, residual_m,
crossing_deg, reprojection_px, camera_parameters, note}`. `position` is a point in the frame of the poses when at
least two cameras with camera parameters both see the thing; otherwise `null`, and `views` still gives pixels (and
a ray per camera when that camera has parameters). `camera_parameters` says where the parameters came from:
`observation`, `robot` (the robot's own camera constants, when the configuration turns them on) or `absent`. With
`absent`, no reading of the episode has a position.

## Self-check
`residual_m`, `crossing_deg` and `reprojection_px` say how well the views agree; `candidates` above one says the text
matched several regions and the best-scoring one was used per view. A reading is an estimate from images, never a
verified state: confirm by moving the wrist camera to look, or from the next packet's views.

## Known failures and the way out
Nothing found, one view only, near-parallel rays, or no camera parameters: `position` is `null` and `note` says why.
Try other words, move an arm so a wrist camera sees the thing, or decide from the views. A service that cannot be
reached gives a reading with nothing found; the episode goes on.

## Constants
`camera parameters`, `robot_cameras.HEAD_POSITION_M`, `robot_cameras.WRIST_MOUNT_POSITION_M`,
`robot_cameras.CAMERA_AXES`, `locate_geometry.EXTRINSIC_CAMERA_AXES`, `locate_geometry.MIN_CROSSING_DEG`,
`locate_service.TOP_K`, `locate_service.MIN_SCORE`, `locate.DEFAULT_SECONDS`, `locate.MAX_TEXT_CHARS`.
