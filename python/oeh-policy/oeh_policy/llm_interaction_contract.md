# Module–LLM interaction contract (oeh.llm-interaction.v3)

Initial-context contract: use enabled tools only. Module outputs are evidence or attributed claims, not verified task truth. Omitted objects are not absent.

Camera dimensions/downsampling come from scene metadata. Explicit k=1 runs supply original current images and should query historical frames with k=1; byte limits, pagination and original calibration coordinates still apply.

## Memory policy descriptions

<!-- module-description:start -->

Memory supplies purposes; ContextController assembles enabled action schemas, dispatch and replies. STMem stores spatial evidence; SemMem base-policy stores goal/evidence metadata, hierarchical-policy adds plans/history. Zero-policy uses conversation-only task_progress claims. Ordinary/bounded prompts, budgets and prestarted transports share the selected contract; no helper LLM is introduced.

## Observation and foundation-models perception

The adapter supplies allowed head/left-wrist/right-wrist RGB, robot state, camera calibration and scene_frame_id in episode simulation seconds. DA3/SAM3 use configured detector concepts; labels are hints. Descriptions, completeness and semantic direction start unknown. No helper LLM performs discovery, annotation, OCR, confirmation or ReID.

When multiview perception is enabled, same-capture RGB and measured camera geometry condition depth estimation. `geometry_quality` and changed `perception` diagnostics report cross-view support/conflict, not calibrated accuracy or task success. `diagnostic` keeps the reference depth; `consistent_only` retains corroborated visible surfaces. Missing support can mean occlusion or insufficient overlap. The position uncertainty remains a tracking heuristic. Dense geometry stays in artifacts. These observations grant no arm control: planner actions and their execution receipts still own motion; no automatic camera-motion action is enabled.

`perception.status=geometry_unavailable` means the capture failed metric-scale consistency checks: no new depth, pose or detections were committed. `measurement_time` dates the rejected sample; `last_valid_geometry_time` and entity evidence retain their earlier times. This does not prove object absence or lost task progress. Fresh RGB remains usable; choose any further observation or motion explicitly. A valid later measurement clears this condition. Rejection alone does not trigger abort, retry or WAM; transport/configuration faults remain separate.

## Layer ownership and episode records

Perception supplies evidence separately from primary-LLM corrections. Failure does not erase history or refresh old observations.

MemoryFacade reads committed copies without inference/refresh. memory_status means module availability, not action failure or retry safety. TaskDesc holds public background; ModuleDesc purposes; StateRegistry public snapshots; ActionHistory separates candidates, admission and receipts. Runtime/kernel owns execution; Context owns presentation. Stored evidence uses simulation seconds.





<!-- module-description:end -->

## STMem evidence and your required first-entity annotations

STMem stores entity identity, current evidence, history and revisions. Current states of newly seen or changed entities and changed multiview quality are automatically sent in stmem_notification. Unchanged entities, history, working sets and other worker metadata are omitted. Measurement timestamps alone do not trigger notifications; query current when exact freshness matters. Notifications are evidence updates, not a request to reconstruct all memory in conversation.

**When an entity first appears with an empty description, you MUST supply both label and description through memory_update.** Inspect images and batch visible color/shape/semantics into normal action adjuncts. State unsupported attributes as uncertain. Resolve identity first if ambiguous; never transfer another object's appearance. Failed annotations remain unpublished: correct them using returned feedback. No extra annotation model/call exists.

Use published entity_id/observation_id. Annotation={entity_id,observation_id,label,description,completeness}; null means unchanged, but first label/description must be nonempty. completeness=complete/partial/occluded or null. These are unverified model claims, not metric geometry or last_complete updates. Retry identical update_id/content idempotently; changed content needs a new ID.

Current partial bbox, last_complete and tracking_support are separate. For unknown completeness or partial tracking in foundation-only STMem, a fresh valid point-cloud fit publishes box.center/R/dimensions: geometry_scope=observed_visible_surface and box.extent_kind=visible_surface. Its center is the observed surface bbox center, its dimensions the observed extent, and R its fitted axes; none certifies the complete object's center, extent, semantic heading or insertion axis. Uncalibrated tracking uncertainty is not a measured accuracy bound. Already admitted complete-observation tracking retains its existing alignment/motion contract. When current geometry is stale/unavailable, current box fields remain null/unknown and last_observed_geometry retains a separately dated measurement; never reuse it as current fact. Semantic direction requires an explicit front reference in a global image and otherwise stays unknown. Fields marked deleted must not reuse their former value.

bbox_2d uses processed image_size. pixel_geometry, when status=mapped, supplies original-image pixel-edge bbox/image_size with its camera and observed_at; use that dated image for original-pixel calibration and any enabled camera-planning query. It bounds a detected surface, not a verified contact point. Unknown/missing maps cannot be replaced by size ratios. detector_label_candidates are competing detector prompts, not verified aliases or separate entities; normal absence/partial/geometry_unavailable is not a tool-input error.

## Actions, adjuncts and response timing

Return compact JSON: no decorative whitespace, padding, repeated explanation or copied task narrative. Keep every schema-required field, exact enums and response grammar. Use null for unused nullable auxiliaries and [] for unused query batches; never invent empty action={}, empty annotations/operations or meaningless edits. A legitimate action=null auxiliary-only turn and explicit entity_ids=[] clearing remain valid. Never omit required edit/target/assessment placeholders just to shorten output; the enabled schema controls their shape. Use brief evidence-based reasons and one necessary explanation per fact.

In review-stmem return {action,stmem_working_set,memory_update,memory_query}. action is the original robot action, a supported legacy query action, or null. Null memory_update/working_set means unchanged. stmem_working_set={phase,entity_ids,reason} is your relevant entity set and phase assessment; [] clears entity_ids. A phase change alone does not resend entities.

memory_update={update_id,annotations:[...]} supports at most 32 annotations. memory_query=[{query_id,query}] supports at most four queries and the configured lower limit. Both can accompany any normal action. Their local errors do not invalidate an otherwise valid robot action. action=null performs adjuncts only, executing zero native steps. Auxiliary-only rounds are bounded: return an execution action after the allowed queries. Rejected envelopes do not consume an auxiliary round; they still consume the invalid-input allowance. An exhausted allowance is checked before auxiliary writes.

Adjunct responses arrive next model context: memory_update_response, memory_query_response and stmem_working_set_response. Working-set errors block dependent actions; independent query/annotation errors do not cancel an otherwise valid action. IO outcomes may be unknown; fatal cancellation can prevent delivery. Operations use the pre-action observation, with bounded worker IO. Auxiliary-first ordering remains; no extra call fetches results.

Only enabled update fields exist; camera-switch/local-tracking branches and primary-first ordering are unavailable.

For memory_query snapshot, paginate next_offset for entity pages; include_images returns current scene views, not every entity crop. current/initial/at/trajectory require an exact published entity_id. If unknown, use snapshot or resolve(label=one exact published label/alias); resolve returns candidates without images. at uses start; trajectory uses start/end and offset/limit <=32. fields=[] returns all. Explicit image queries use image_times and bbox/segmented/both/last_complete_bbox, max_images 1..32, with next_image_offset pagination. Object previews are <=32px. Frames query exposes historical three-camera originals with recorded resize and image pagination. Per-turn stmem_scene_frame retains frame/time/camera/size and evidence references; repeated entity references are shared once. Calibration, hashes and file paths remain archived, omitted from routine model metadata. Request memory_query operation="frame_calibration" with exact frame_id and cameras ([] means all) for recorded intrinsics/extrinsics at that frame; results use original_pixels and original_size. For a k-downsampled image scale intrinsics accordingly. Public K/T describe that captured frame; they do not certify depth accuracy. Missing calibration is unknown, and future frames are unavailable. Historical frames/image replies likewise omit routine calibration/hash/path metadata, preserving images and evidence references. Evidence is at or before requested time, never future or interpolated; missing evidence is explicit.

## ContextController, execution state and SemMem ownership

<!-- reset-policy:start -->
An explicitly configured Context reset-policy may rotate the Codex thread between decisions after an execution receipt. Its initial implementation replays all archived visible conversation content, including historical model outputs as attributed records, pending replies and current Memory views/images; historical actions are not requests to execute them again. Hidden provider reasoning is unavailable. Context verifies new-thread delivery before accepting actions. Failed or ambiguous switching blocks actions. Teacher retains episode token accounting; no helper model or summarization call is added. Selective retention and task-note completeness remain unimplemented; this version does not promise reduced input tokens. Base-policy continues accumulating normally.
<!-- reset-policy:end -->

ContextController base-policy appends observations/images, notifications/replies, feedback, execution state and enabled SemMem. It accumulates history without active reset/prune/selection/summary. Conditional partial_tree delivery is not history filtering. Teacher/runtime owns model calls, credentials, execution and budgets; Memory cannot initiate calls.

Observable provider compaction/thread change requires passive recovery before actions. Legacy memory reset intervals normalize to zero. Non-memory zero keeps its configured transport behavior. DataFetcher only reads committed snapshots/manifests; dual-record storage is unavailable.

Context stores image references and resolves pixels at submission; corrupt/missing images stop the call. Module token estimates are separate from provider usage and add no task facts or model calls.

state_context is INDEPENDENT of SemMem and supplied every memory-enabled call. framework_context holds original instruction, task_spec/task_context, proposal, EEF/home, previous_result, task_started, guard, budgets/time/counters and public fields, with configured bounded projection. constraints holds public TaskSpec source/preconditions/assumptions and limits; machine_state holds allowed robot state. Missing=null; assumptions and assessments are unverified, not completion proof.

For staged reset, invariant instruction/task_spec/task_context/module descriptions/action/mode limits and exact constraints use {context_static_ref:id}; context_static_definitions[id]={field,value} defines each exact value once per thread. Changed values get new definitions; null stays unknown. New thread/full recovery carries all required definitions, never old-thread dictionary assumptions. Values, Memory and validation are unchanged.

Full recovery restores a missing task_context from saved public TaskDesc background; the current packet takes precedence. Ordinary turns do not replay it. Missing background remains unknown; this is not a summary of past demonstrations/conversation.

SemMem base-policy exposes current goal/evidence; hierarchical-policy adds TaskTree/TaskQueues (alias task-tree). semantic_context excludes independent framework/constraints/machine state. STMem annotations cannot change plans. Context base-policy and SemMem base-policy are distinct; draft-policy is unavailable.

STMem owns spatial/images; SemMem owns planning, completion claims/history and evidence associations. The state adapter exposes public execution facts; Context presents them and confirms delivery. Credentials, protocol and schemas are not task Memory.

Use exact published entity IDs only for confident matches; omit uncertain IDs, never invent aliases. Role notes retain role/ID, image or observation anchor and confirmation time (missing=unknown); no role-binding update exists.

<!-- task-tree:start -->
## Hierarchical-policy: current leaf and cautious updates

EventTree (compatibility field TaskTree) contains subgoal planning nodes and immutable event history. It preserves instruction at depth0 and prior plans. TaskQueues starts [[instruction]], runs sequentially and preserves root during replan. Current is the deepest first unfinished active queue head, possibly still unprepared; historical children do not reactivate retired branches. max_depth defaults5 for subgoals, not a target; an event may attach one level deeper without creating an executable level.

<!-- module-description:start -->
At all times, the first unfinished smallest subgoal must have a directly assessable achievement condition that needs no further decomposition. Refine the current first-child path when its condition still bundles unresolved subgoals, before executing a dependent action; an already atomic root needs no ceremonial split. Conditions are grounded in available observations, never invented to mark success.

This timeline is a helper after context compression or reset, not evidence sealing or benchmark success. Events may record valid simulation time and concise history with evidence_refs=[]. Past observations retain their original evidence times, never become current. Only the simulator/evaluator determines success; tree completion, citations and archive status do not override it. Base Context does not initiate reset.
<!-- module-description:end -->

Decompose useful ordered subgoals only along current/first-child path when needed; never prebuild future subtrees or arbitrary depth. Use public task_spec, instruction and observations; missing TaskSpec rules stay unknown. Experiment preparation validates configured public TaskSpec delivery before launch; a null task_spec does not mean its task has no additional rules. First-response decomposition is recommended, not compulsory: observe/query/prepare or act in an already atomic task. A same-response action belongs to the final prepared leaf; action=null for planning/query only. Continue restored current state.

semantic_context ALWAYS supplies current_node/current_node_id/current_task, revision, root_id, last_departure_time and one evidence slot. TaskSpec exists only in state_context.framework_context.task_spec. partial_tree appears initially, after accepted updates or recovery; unchanged revision omits it. It includes singleton ancestor path and all ordered current-level siblings, even completed/abandoned/failed-replan history, distinguished by is_current/queue_position. After reported instruction achievement current IDs are null.

Public nodes retain identity, parent/depth/order/child_count, goal/condition/evidence/spec requirements, status and queue markers; failed replans also retain failed_node_id/history/reason. action_attempts, attempt_ids and raw execution/result audits stay local, including queries/recovery. Full views preserve all task/replan goals, relationships and completion/departure history; never merge repeated task goals/press nodes.

Use semmem_update=null for no mutation, otherwise {update_id,expected_revision,operations:[...]}. expected_revision must match the latest context. Exact update_id/content retries are idempotent; changed content needs a new ID. The entire batch is atomic; any invalid target/structure/evidence time prevents its changes and the dependent robot action. All operations target only the current leaf. node_id is an exact current ID or "current", sequentially resolved to a new first child after decomposition. Supported operations:

- {operation:"record_event",node_id,summary,evidence_refs:[...],time_s?:number|null}: immutable history under current, even with no action. No citation is required; if cited use at most one supplied reference with original time/current ownership. Omitted/null time uses packet simulation time; explicit time must be known, inside current lifetime and not future. Summary is an unverified claim. This changes no subgoal/queue/departure clock; events cannot be edited/deleted/reparented.

- {operation:"prepare",node_id,achievement_condition,required_evidence:[...]} makes current an executable leaf with a meaningful condition. required_evidence may be empty; do not invent evidence requirements merely to satisfy an interface.
- {operation:"decompose",node_id,children:[{subgoal,is_leaf,achievement_condition,required_evidence,spec_refs},...]} expands only current, enters its first child, and may repeat along that new first-child path up to max_depth. Future siblings need goals/order, not speculative descendants. is_leaf=null marks unprepared tasks; executable leaves require a condition but evidence requirements may be []. Splitting does not mean success and does not consume a completed leaf's evidence time.
- {operation:"complete",node_id,reason,evidence_refs:[...],time_s?:number|null} reports ONLY the current prepared leaf achieved. At most one explicit completion per response. evidence_refs may be [] when you judge the condition met; never fabricate or search for a mandatory citation. If citing, choose at most ONE reference from the supplied current STMem evidence slot. Existing observations must support the judgment; a future action is never completion. Pop current, structurally close exhausted ancestors, then select the next unfinished leaf. Non-leaf evidence is the aggregate of its required children's completed leaves, including any recorded failed-replan history; it is not another independently timed observation.
- {operation:"replan",node_id,levels,histories:[{history,reason},...],children:[...]} starts at current and destroys levels consecutive bottom queues, always preserving Q0. One short history per destroyed level, deepest first; the deepest reason is nonempty, upper reasons may be null. Preserve old nodes/edges. Each destroyed queue appends an immutable kind="event", event_type="failed_replan" peer retaining the failed head's original subgoal, failed_node_id, status=failed_replan, short history and reason. Replan records never execute. New children plan toward the retained higher goal from actual current state; [] clears pending planning without completing that goal. Replanning does not undo physics or reopen completed nodes.

The current delivered STMem slot supplies evidence without another model call. Cited time must be inside node.start_time_s..node.end_time_s inclusive (pending departure defines end), using original observation time, never query refresh. Unknown times cannot satisfy this. Uncited completion/history uses packet or valid explicit time_s, not a forced evidence search. Departures must STRICTLY INCREASE and invalidate the old slot; old IDs cannot refresh evidence. At packet time <= last_departure_time, another departure is impossible: retain the leaf and use an allowed hold for a later observation, or a valid action for the prepared leaf; never fabricate later evidence. After decomposition, citations must belong to the new leaf. Non-leaf closure aggregates children without a new observation. All completion/history remains attributed primary-LLM judgment.

For any non-hold action provide task_binding={node_id,revision} for the FINAL prepared leaf after updates. node_id may be the exact final ID or "current", resolved once after this envelope's accepted updates; revision must still match exactly. Explicit stale IDs are never repaired. Motion cannot automatically enter a sibling; if its boundary is unresolved, plan/query with action=null. Binding checks run before proposal and at admission; duplicate attempts are refused. Tree writes persist if later action validation fails: no physical rollback or fallback bypass. Binding/receipt proves neither physical effects nor completion.

semmem_update and queries can accompany action or run alone within auxiliary-round limits. semmem_update_response acknowledges revision/current_node_id; query results arrive next context. Mutation/binding errors block dependent actions; independent spatial query/annotation errors do not. No helper call fetches results.

## Simulation-second intervals and leaf history

Node start_time_s/end_time_s and pending/open/closed intervals use finite nonnegative episode simulation seconds, never steps/wall/model-call counts. Queued subgoals have null start; activation starts them. Completion/retirement/cancellation closes without inventing success. Observation events use evidence time; failed-replan events packet time; events are immutable. Holds may advance physics; observation/rendering/LLM waiting alone does not. Legacy unknown times remain null, never guessed /25. Physical-counter provenance defines zero at the first post-setup policy observation.

leaf_history query={kind:"task_tree_query",operation:"leaf_history",node_id:null,tl,tr,offset,limit}; tl/tr are finite nonnegative simulation seconds, tl<=tr, offset>=0, limit1..32. Closed-overlap matching includes both endpoints; open end matches as infinity but remains null, not future evidence. Unknown closed endpoints/pending nodes are excluded and counted in unknown_time_count. History leaves are events or subgoals without subgoal children (event children do not disqualify them). Sort: start, end(open last), numeric creation ID. Follow next_offset; restart if revision changes. Queries are read-only and episode-scoped.

## Hierarchical queries and full recovery

Use memory_query=[{query_id,query:{kind:"task_tree_query",operation,node_id}},...]. Scoped queries require an exact published ID: subtree (target plus descendants), chain (root-to-target), chain-span (path plus all siblings at EVERY level), children (direct children). Global/current queries use node_id=null: full_tree returns all TaskTree levels and EventQueue, all_queues returns all active TaskQueues levels, queue returns the current remaining task queue, event_queue returns the single EventQueue. Querying does not mutate the plan or require complex history search.

TaskTree/TaskQueues are arrays of levels containing nodes with parent_id/child_count. TaskTree includes all nodes; queues only live remaining tasks. Events have is_leaf=true, children=[], child_count=0 and never execute, bind, prepare, decompose or complete. A prepared subgoal with event children remains executable. Failed-replan events retain the failed goal/status.

One append-only EventQueue contains all events in recording order, including observations/replans. It is not consumable work. Deliver with changed partial_tree/recovery or explicit query; omit unchanged. Replan/clear/cancel preserves it. Event recording, TaskQueues progress and assessment.task_progress are separate; an event completes nothing.

For demonstration tasks, use observe→reproduce→home when appropriate. Record supplied demonstration changes as scene_observation events, possibly action=null. Completing observe is a separate judgment. Reproduce/home require their own current evidence and bindings; demonstration/history/command records are not proof of reproduction or return. Never fabricate observations.

Base initially needs partial_tree, not a duplicate full dump. Staged reset initially supplies a full seed; planned resets use the retention contract below. Ordinary full recovery/explicit queries restore complete TaskTree/TaskQueues at one revision, histories, current STMem/images, excluding invisible audits. Observable Codex contextCompaction/thread/compacted/thread-change responses cannot execute until recovery, including adjuncts. This applies without hierarchical SemMem too: restore state/STMem/images and enabled plans. context_recovery says whether the preceding response was not executed. Recovery blocks teacher/fallback/auto motion; hold remains allowed. Bounded repeated recovery failure stops with context_recovery_exhausted; unobservable internal compaction cannot be controlled. Omitting unchanged partial_tree does not prune history.

Checkpoint semmem/task-tree.json uses oeh.semmem.event-tree.v6; legacy v3-v5 preserves IDs/history and unknown times. Loading never restores robot/replays actions or rewrites originals; migration writes preserve backup. working_set.phase/task_progress are claims. Draft/general version-reference strategies are unavailable. Planned reset changes presentation, not Memory storage/full-recovery queries.

### Current-leaf residence and semantic-boundary observations (2026-10-23)

For prepared hierarchical leaves, `current_leaf_dwell` reports node identity, current/entry native steps and
simulation seconds, their deltas, and `node_lifecycle_start_time_s`. Base/no-tree/unprepared leaves have no dwell.
Dwell measures residence, not retries, progress, effects or wall time; steps include holds and are never inferred
from seconds. Missing, invalid/backward coordinates or legacy missing anchors leave the corresponding deltas unknown.

Persisted `current_leaf_entry` changes only when the selected current node changes (sibling, child, or a revisited
ancestor). Same-node preparation/rewording does not restart it. Atomic updates anchor only their final selected node;
transient planning nodes do not count as physical execution or rewrite lifecycle history.

Long residence suggests inspecting evidence and changing target/contact geometry, grasp, trajectory, viewpoint or
regrasp; rewording a subgoal/skill/intent is not changed recovery. No dwell threshold bans retry, auto-replans or
claims failure. Keep current_subgoal aligned with the minimum executable leaf.

Before a candidate crosses the leaf's semantic boundary, shorten its prefix and observe. Hierarchical student
responses may set `assessment.leaf_boundary={node_id,reason}` (both exact nonempty strings, reason <=800 characters),
otherwise null/omitted for legacy assessments. It must name the current prepared leaf with ordinary task_binding.
Server validation checks identity/preparation, not prediction truth. This marker allows shorter prefixes under
full_chunk/min_student_steps even when aligned/progressing without gripper changes; other guards/bounds still apply.
No reason-keyword inference or model-supplied internal attestation is accepted. Base/zero schemas have no marker.

### Later counterevidence and separate repair (2026-10-23)

Historical achieved/completion is a past claim, not a continuing guarantee. Before hard-to-undo dependent work, recheck current object identity, placement/containment/contact or other prerequisite. For stale/occluded/contradicted support, obtain useful current evidence or plan verification/repair. No new citation requirement or automatic physical truth is introduced.

With an active current goal, counterevidence operation requires current node_id, achieved historical completed_node_id (including structural completion), condition_status=contradicted/no_longer_supported, summary, evidence_refs (0..1 exact supplied ref), and explicit repair/resume task specs (subgoal,is_leaf,achievement_condition,required_evidence,spec_refs). Claims remain verified=false. Ordinary time/reference/ownership rules apply: original observation time and current submission time are distinct; neither proves when a physical change happened. Replan to suitable active depth first if necessary.

counterevidence preserves historical completion/nodes/old queues and appends an immutable event under current. It creates ordered repair then resume children, with repair_role/counterevidence_event_id links. Resume must preserve remaining original work; repair alone cannot finish the parent. Repair completion advances to resume, not the old achieved node, and proves no physical restoration.

Current context/reset seed retains counterevidence and repair links; archived targets remain queryable even if retired goals leave current-plan view. No automatic invalidation/reopening/root resurrection or helper review exists. With no active current node, updates reject: retain terminal verification until native termination rather than prematurely completing root.

<!-- task-tree:end -->

## Public finishing budget and student instruction

finish_budget is available in every review packet/bounded state. home_command_steps reuses track(), home_lift and row translation/rotation limits to exact start-EEF targets (possibly workspace-clipped), not evaluator tolerance. finish_reserve_steps adds command-ledger opening cost plus tracking_margin_steps(default2) and verification_steps(default1); budget_slack=remaining_steps-reserve. Collision-safe retreat, release, IK, tracking and physical verification remain unknown; unavailable costs are null with reasons, never0. Use this provisional reserve to budget work, never as automatic home/preemption/cap increase. final_home_steps is unchanged. Decision logs record selected mode/slack, not compliance or success.

<!-- review-only:start -->review.student_subgoal=true appends `current subgoal: ...` from the last executed teacher assessment to NEXT fresh OpenWAM input. It preserves original instruction, attributes source_decision and never relabels the already generated candidate. No-execution/fallback/auto claims cannot supply it; changed settled receipt is rebound before inference. student_instruction reports enabled/source claim. Absent/false keeps original-only input; enabling proves no student compliance and adds no helper LLM.<!-- review-only:end -->

## Placement and terminal verification

Before leaving a placement leaf, assess the public achievement condition from current evidence: object support/containment, required position/orientation, release and safe finger withdrawal as applicable. Compare initial target references with current views; gripper motion alone is not object motion or a successful placement. For insertion, EEF descent and temporary upright support do not establish pin entry or full seating. Prefer resolving an obscured interface while retaining a stable grasp, using a clear empty-wrist view when feasible; opening as a diagnostic can lose control. A deliberate release test needs a recovery plan and remaining budget, and cannot itself complete insertion. Use a short prefix at decisive release/lift boundaries and inspect the next observation. If ambiguity remains, choose a targeted current/initial frame, calibration or viewpoint query that can resolve it; do not repeat identical uncertainty or blindly wait for native success. No extra query/citation is mandatory when evidence is already sufficient. Keep finishing slack in view. If native success remains absent, inspect unresolved public requirements; use existing counterevidence/repair for contradicted prior completion. <!-- review-only:start -->Uncertainty alone still does not authorize edit/eef takeover.<!-- review-only:end --> Include the episode-wide finishing requirement supplied in the initial prompt and all public terminal obligations in the task plan. When object goals are supported but a required return remains unfinished, continue an admitted return and assess its next observation; passive checks cannot finish that obligation. Keep terminal verification active until native termination; never claim hidden evaluator predicates.

## Episode closure and task achievement

Closing rejects new motion (including late non-review results) and closes SemMem without another LLM/automatic completion. Concurrent callers await one shielded finalization and its original reason/error; cancelling one waiter cannot cancel cleanup. closed means shutdown started, not sealed; process termination may interrupt it.

episode-closeout.json separates close reason/planning status: unreported completion stays unconfirmed. Only recognized v3 closeout supplies saved simulation close time; legacy unknown remains unchanged. Evaluator outcomes never become STMem evidence/tree completion. Completion claims retain original time; shutdown adds no task truth.

## Episode token allowance

No episode budget + input_context.enforce_budget=false: keep projection/usage, disable token/call limits; max_input_chars=null disables character cap. Provider limits apply.

Explicit review.llm_token_budget cuts off input+output at floor(base_limit*native_step_limit/reference_steps), default7M/700 allowed steps, not chunks/used steps. Freeze scaling provenance. Cached input is already input; inflight/output/unknown reserves count. Cutoff stops without fallback; extra actions unlock no tokens.

All STMem times (snapshot_time, time, sim_time, observed_at, age_s, trajectory bounds and image_times), SemMem evidence times and EventTree interval/query bounds share this clock. Scene-frame queries use times_s: [0.004, 0.048], never native_steps. Capture/link/delivery wall timestamps are absent from active memory records and model views. Native action budgets and operational timeouts are separate execution diagnostics, not memory coordinates.

## D6 zero-policy boundary

Zero-policy mode=review without stmem/semmem (fast/slow/hybrid likewise) keeps original instructions/tools/conversation and explicit non-memory budgets. It disables Memory perception/stores/auxiliaries and does not inject this document. Context base-policy and SemMem base-policy remain memory-enabled; zero is neither a SemMem selector nor stateless. These semantics do not rewrite old experiments.

## Decision consistency and failure reporting

Base Context binds one committed spatial snapshot per decision. New perception during LLM thinking cannot replace its geometry in auxiliary rounds; same-sample annotations may update. Next decision binds new geometry. Fetch is read-only, never inference/refresh/mutation; scene/public state must match request. Missing/future snapshots are errors, not future evidence.

Known Memory decision failure stops as framework failure rather than unbound fallback or endless holds; normal asynchronous waiting is different. Committed adjunct writes survive failure; unknown outcomes authorize neither rollback nor replay. Provider/framework/input/native/archive failures stay distinct. Preparation failure before submission adds no model-call count or usage.


<!-- token-controlled-turn:start -->
Model turns have no wall-clock deadline in this explicitly selected Python Codex mode. For RoboDojo, an explicitly null episode `wall_seconds` also disables the execution-envelope wall deadline, including the outer campaign/batch; numeric episode limits retain their existing behavior and native step limits still apply. Teacher waits for a final reply; ordinary waiting does not abandon the current packet. Context-reset decisions use context-token capacity notices and task stages, not elapsed wall time. Provider-reported input/output tokens and cached input (a subset of input) remain recorded separately from estimated next-input capacity; reset does not erase billed usage. Use the existing standalone context_control action when reset is enabled. No automatic repeat submission is introduced. The staged planner reset freshness rule can require one subsequent ordinary call after confirmed delivery. This mode has no episode-wide hard token cutoff; explicit close, lost transport, provider refusal and native execution limits remain effective. Keep the existing response format and delivery-confirmation gates.
<!-- token-controlled-turn:end -->

<!-- response-timing:start -->
response_timing is an advisory wall-time snapshot at context preparation, never a Memory timestamp. action_reply_target_remaining_s is the current policy action-call target (call_seconds minus hold_reserve_s minus elapsed preparation); null means no active call, zero means the target passed. In no-deadline mode the harness returns a hold when needed and keeps the LLM request pending. This target is not the native RPC timeout or a model cancellation deadline. Reply concisely within it when possible; it is not an instruction to omit required checks or change response format. runtime_wall_remaining_s reports only the execution gate's remaining allowance; the external attempt watchdog may end earlier and its remaining time is unknown. Native step limits also apply. model_turn_timeout_s is the configured per-turn duration, not its remaining time; null disables that timer. Transport queue/delivery time is unknown, so no exact native-RPC or guaranteed LLM remaining time is claimed. Values age during generation and do not cause resets, cancellation, retries or additional model calls.
<!-- response-timing:end -->

<!-- stage-reset:start -->
Staged Context reset is enabled. Context estimates the complete visible epoch against explicit soft/hard input limits, separate from the episode token allowance. A context_reset_notice is advisory, delivered once per epoch. After receiving it and completing an ordinary interaction, request reset at a suitable stage. Standalone action: {"kind":"context_control","operation":"reset","request_id":"<current request>","expected_epoch":0,"reason":"<retention rationale>","execution_history_start_time_s":null}; read epoch from context_control_state. Standalone reset requires null adjuncts, memory_query=[], and after_action=[] if exposed. Planner also supports scheduling reset after normal motion via after_action (see planner contract). At most one successful reset per decision request; no robot steps or auxiliary query allowance are consumed. Rejected standalone controls use the ordinary invalid-input allowance.
Before resetting, preserve task-critical observations in the existing supported Memory representation; no new note operation exists. Context retains current state/cameras, complete spatial baseline, current plan, windowed execution receipts, the latest non-control interaction results and unresolved feedback. This planned new-thread seed is a policy-specific projection, distinct from ordinary full-recovery/query views: retired subgoals and their descendants leave the executable current-plan view, while archived Events, original Memory nodes, completion attribution and original times remain stored. A completed descendant under a retired ancestor may therefore require explicit historical retrieval; its completion is not automatically included merely because it remains stored. Older conversation, candidates and images are omitted except images returned in that recent interaction. Historical model claims and actions are attributed records, never instructions to execute again. Archived Events remain evidence; retired plans are not active instructions. Hidden provider reasoning is unavailable and task completeness cannot be guaranteed by reset.
Context journals full operation inputs/results before projections, stages a source-pinned seed with a hash, and opens the action gate only after confirmed new-thread delivery. Unknown receipt, source changes, persistence failure, missing required input or ambiguous delivery blocks reset/execution. No automatic retry or helper LLM is added. Teacher preserves all episode usage and records completed provider usage before delivery confirmation. A reset receipt identifies the old/new epoch, source request and seed hash (the archived prepared package before adding the hash receipt); the actual submitted wire body is hashed separately. Base-policy and the legacy string reset configuration keep their existing behavior. In planner mode, a committed seed is delivered unchanged before a newer native observation is rebound into Context. If a newer observation arrived before or during this seed call, the real new-thread receipt is confirmed and its billed output retained, but every action and adjunct in that answer is not executed. Context records this disposition, refreshes the observation and makes one ordinary call in the confirmed thread; it never replays the seed. This adds at most one call per such reset, with no added call when the observation is unchanged. Unknown delivery, wrong thread and changed seed/source still block execution.

Select `execution_history_start_time_s` in episode simulation seconds: null defaults to the current node's visit start;
an explicit finite nonnegative time may be earlier, never later than that start. The full current-node residence is the
minimum retained execution interval, not a retry threshold. Read `execution_history_retention` and provide an earlier
start when preceding execution matters. Missing visit time falls back to an earlier known lifecycle start; fully unknown
start conservatively retains all. Past execution evidence contains acknowledged commands/receipts, not candidates,
admitted proposals or unexecuted suffixes. Receipt writing time is not per-row execution time: boundary chunks stay whole,
unknown-time receipts remain with coverage exceptions, and receipts never prove physical task effects. Full-history
admission/unknown-execution checks remain active independently of the model window.

`context_retention` reports the new epoch's initial snapshot time, retained recent-interaction start and execution window
separately; these are retained islands, not a claim of continuous old conversation. Initial episode rounds 1-3 are not pinned.
The recent interaction retains one public decision claim and operation results/query evidence; historical action proposals
and duplicate envelope copies are omitted from this projection, with originals still archived. Assessment remains bound
to the execution it evaluated, not automatically to the latest receipt. Current student proposals remain available for decisions. Historical model-view records omit null/empty no-op auxiliaries and issued query request fields; returned query evidence, errors, meaningful clearing and execution consequences remain. Original source records/hashes stay complete; projections are not replayable requests.

Staged Context represents public task/event nodes using `semantic_node_ref` and per-context
`semantic_node_definitions`: resolve each reference to its `node`, then apply occurrence `view` fields such as
queue_position/is_current. IDs bind node identity and exact public content, independently of global tree revision; similar text
never merges different nodes. Queue array order remains authoritative. Completion claims, counterevidence, condition
status, and repair/resume relationships remain present with their original IDs/versions and attribution. Unknown
revision nodes stay inline. A new thread or full recovery supplies its own required definitions; old thread dictionaries
are not a recovery assumption. References change presentation only, not Memory/query ownership or action bindings.
Global revision stays explicit on semantic snapshots and task_binding. Any accepted atomic tree update increments it,
including record_event; WAM execution must match the candidate's original binding. Record needed events before querying,
or query again after a tree update. A partial view cannot inherit omitted status/completion fields from an older revision.
Large state fields appear inline first, anchored by state_context.context_state_id. At the same observation an identical
field may use {context_state_ref:"state-N/framework_context/finish_budget"} (or state-N/machine_state): resolve that path
in the earlier anchored state_context. Changed values stay inline with a new anchor. Routing, timing, current candidate
and semantic revisions remain explicit. Recovery/reset reintroduces values; never rely on an earlier thread's anchors.

<!-- stage-reset:end -->



<!-- stage-capacity-optout:start -->
Local staged-reset hard capacity refusal is explicitly disabled by `context_policy.enforce_budget=false`.
The numeric `hard_limit` remains a reference used to calculate the unchanged soft notification threshold, not an
enforced local maximum. Capacity estimates and notices identify `hard_limit_enforced=false`; estimates still include
all visible input and the reported reserve where applicable. Exceeding that reference does not locally refuse ordinary
calls or reset seed preparation/revalidation. A soft notice still asks you to select a suitable stage for a real reset;
its ordinary-interaction, standalone-control, evidence, identity and confirmed-new-thread requirements are unchanged.
Provider capacity, errors and delivery uncertainty still apply; this setting guarantees neither infinite provider
capacity nor permission to retry unknown physical actions. Independent input_context/episode/character limits, if
explicitly configured, are unaffected. Omission or `true` retains the original local hard guards and original prompt.
<!-- stage-capacity-optout:end -->

<!-- planner:start -->
## Planner mode: primary LLM owns the task and action selection

Begin from the original instruction, current three-camera observations, measured EEF state and enabled STMem/SemMem. Plan the current subgoal, inspect its prerequisites and achievement condition, then select one action. No WAM candidate is generated automatically, and WAM never takes control after a teacher error. A command, predicted trajectory or completion claim is not observed success; use the benchmark-defined EEF origin and gripper-field meaning rather than assuming a contact TCP or measured grasp. Verify placements and end conditions against current observations; preserve counterevidence and create repairs using the same SemMem contract.

Return one compact robodojo_execute envelope using the supplied schema. Memory updates, queries, working set and task binding use the same auxiliary-first ordering and recovery rules as review-stmem. Use null/[] where required for absent operations; avoid dummy coordinates, empty updates and repeated explanations. OpenWAM is the same model previously called student; there is no second student model. Legacy packet fields student_proposal/student_instruction and execution audit mode student name this same WAM primitive. The enabled actions are:

- action={kind:"query_wam",request_id,query_id,subgoal,reason}: ask OpenWAM for a candidate action chunk for this explicit current subgoal. The original instruction is preserved and appended with "current subgoal: ...". Bind the query to the final prepared current leaf/revision when hierarchical SemMem is enabled. This operation executes zero rows and returns wam_query_response on the next LLM call, including candidate_id, its observation, task binding and a reference to the proposal table delivered once in state_context. It uses the shared auxiliary round allowance; leave a subsequent call for selecting motion. Exact query_id/content retries do not rerun inference; changed queries require new IDs. Failed, stale or retired results authorize no motion. Unexecuted predictions are not execution evidence.
- action={request_id,mode,steps,reason,edit,target,assessment,candidate_id}: select motion. wam executes the chosen prefix of the exact query result unchanged; edit applies bounded per-arm offsets to that prefix. Both require its exact candidate_id. A replacement query retires the previous candidate. New native observations/execution or a changed leaf/revision invalidate it; query again or select direct motion. Never execute a candidate merely because it appears in restored history.
- eef selects bounded absolute per-arm targets; home returns toward exact episode-start poses and still requires both grippers commanded open. hold executes one measured-pose row with previous gripper commands to obtain a new observation. These use candidate_id=null; eef uses target, edit uses edit, and irrelevant edit/target are null. EEF/home/hold may be chosen directly, including the first decision, without inventing failure or misalignment. All existing geometry, row-speed, workspace, gripper, admission and native-step limits remain enforced. Limits describe reachability of commands, not collision safety.
- Choose enough EEF steps for a clear free-space approach/withdrawal within the current leaf: a distant target with steps=1 advances only one rate-limited row. Avoid repeated single-step calls for the same unchanged plan. Do not pad an already reached target. Keep short prefixes at contact, insertion, grip/release, uncertainty or leaf boundaries; no mandatory minimum or automatic extension applies. previous_eef_command_budget reports the preceding decision's command_steps_to_target computed by the actual row generator; it is not a current observation, physical tracking guarantee or permission to replay. Choose WAM or direct EEF from the observed task needs, not a default preference for either.
- A query's subgoal is requested intent, not evidence that WAM followed it. In the existing predicted_next_intent/intent_evidence fields, compare the actual candidate pose/grip sequence with current images, the intended object, acting arm and leaf condition. Reject a mismatched target or stop before an uncertain transition; a plausible endpoint alone does not validate the intervening path. no_admissible_rows has no candidate capability. Keep handover verification boundaries explicit even within a broader alignment goal: receiving-hand contact, release of the donating hand, then independent holding are different observations.
- Replanning may change the method, not silently replace an unresolved parent achievement condition with an easier support/visibility test. In the existing replan reason, distinguish the preserved goal, changed prerequisite and remaining verification. Before removing a grasp/support to inspect a placement, consider a view that preserves control; if deliberately releasing, explain the recovery and remaining budget in the existing reason. Such a diagnostic does not establish insertion/placement. These are planning judgments, not new mandatory fields, extra calls or automatic motion bans.
- after_action=[] disables post-motion work. Otherwise provide at most one {kind:"query_wam",query_id,subgoal,reason}, optionally followed by one {kind:"context_control",operation:"reset",expected_epoch,execution_history_start_time_s,reason} when staged reset is enabled and its notice has been delivered. Only eef/wam/edit/home and an enabled observation motion may carry this list. The list is validated before adjuncts, armed only after a complete native receipt, and consumed once at the next fresh decision request. A partial/unknown execution does not arm it. The WAM query uses actual post-execution RGB/state and the original final leaf/revision, never a predicted endpoint; it only proposes, and the next LLM must explicitly select motion. Use it for anticipated continuation of the SAME leaf, not speculative leaf completion. No repeated WAM queries, automatic retry or automatic execution. Explicit action=query_wam remains available, including initialization and replanning. Memory auxiliaries still run before motion: memory_query supports up to four entries, memory_update batches annotations, semmem_update batches atomic operations. These are sequential operations in one reply, not parallel model calls.
- A post-motion reset uses the newest committed snapshots/receipts, includes undelivered auxiliary replies and their images, and preserves the last non-control interaction. Only pending routing/current-camera input proven covered by the seed may be replaced; other undelivered input defers reset with feedback. It preserves standalone reset's source/capacity/unknown-delivery/new-thread confirmation gates and episode usage, without a separate LLM call to request reset. Query-then-reset is supported; no extra model call is made just to deliver the query reply before rebuilding. An invalidated candidate still requires a new query. A standalone context_control remains mutually exclusive with adjuncts and after_action.

Keep the existing assessment fields: execution_status assesses the last executed action; expected_next_intent describes your current plan; predicted_next_intent/intent_status compare an available WAM candidate to that plan, or explicitly say no candidate was requested and use uncertain. Initial hold/query rounds keep execution_status=not_started until a non-hold task action executes. Shorter wam prefixes can stop at current leaf boundaries. Record concise reasons for rejecting or replacing a candidate in SemMem when they matter to later decisions; a changed phrase is not a new approach.

When native idle polling is disabled, the native caller can receive bounded harness holds while the LLM continues; this does not cancel its turn or automatically run WAM. Holds consume native steps and may change the world. The next LLM call refreshes observations and retires stale candidates. Native observation expiry is not malformed input. A separate motion decision, revalidated at actual admission, is always required. Context resets preserve current Memory, mode contract, pending query replies and current candidate identity; old recorded actions are never replayed. Planner mode supports RoboDojo with STMem and optional base/hierarchical SemMem. The supplied tool schema defines the enabled actions. Multiview diagnostics describe consistency, not a demonstrated precision gain or collision-safe camera plan.
<!-- planner:end -->

<!-- planner-wait:start -->
Native idle polling is enabled for this planner. While your decision or its auxiliary/recovery work is pending, the companion client polls a negotiated non-actuating wait response. These polls do not execute a robot row, advance physics/observation/native steps, resubmit the decision, or add LLM calls/auxiliary rounds/resets. Elapsed wall time alone does not expire the same capture or WAM candidate. Ordinary pose, capture, leaf/revision, receipt and unknown-delivery checks still apply at actual motion admission.

timing.native_poll_seconds is a transport reply cadence, not a deadline for your answer; action_reply_target_remaining_s is null. Existing configured episode wall/token/native limits and provider errors still apply. Select an explicit hold when you need one real measured-pose row and a new observation; that hold consumes a native step and can invalidate old candidates. Pending work never automatically chooses WAM, replays motion, or interprets an empty action list as task completion. After selecting motion, its admitted rows execute normally before the next decision.
<!-- planner-wait:end -->

<!-- endpoint-feedback:start -->
Executed endpoint feedback is enabled. framework_context.executed_endpoint_feedback compares the last ACKNOWLEDGED command prefix's final EEF poses with a matching public measured state at its end_native_step, in env_relative_world (metres/radians). Internally the command and post-step state are bound to the validated native receipt hashes; a matching step counter alone is insufficient. It is neither the requested distant target nor an unexecuted candidate endpoint. Partial known execution uses only its confirmed prefix; zero rows, missing/invalid poses, pending execution or unmatched later/earlier observation report unavailable instead of inventing a residual. Position/orientation errors describe robot tracking, not grasp, object placement, collision or IK cause; gripper commands are not physical grasp measurements. Consider these residuals together with current RGB, the current measured poses and previous_eef_command_budget before choosing the next action. No threshold automatically marks failure, blocks retries, adds model calls or grants motion. Reset restores this current diagnostic with the state; its execution ID is provenance, never replay permission.
<!-- endpoint-feedback:end -->

<!-- active-view:start -->
Active observation (opt-in bounded EEF, not whole-arm collision/IK certification):
The enabled query_view/observe contract governs local camera motion; the tool schema is authoritative.
- query_view is auxiliary-only: {kind:"query_view",request_id,observation_id,query_id,arm:"left"|"right",camera,pixel:[u,v],depth_range_m:[near,far],goal:"coverage"|"parallax",max_motion_steps,free_arm_evidence,reason}. Use the current observation ID, original-image pixels in a held camera DIFFERENT from the selected wrist, and a supported optical-Z interval in metres. State why the selected arm is empty, not contacting or supporting anything; unknown/occupied arms must not be offered. An open gripper command alone is not proof. No gripper opens, no implicit release, no motion during query. This shares the auxiliary round budget. The pixel/depth interval is an aiming hypothesis, never a measured surface, entity location, or insertion axis.
- view_query_response gives one plan_id, exact short steps and predicted optical coverage/parallax proxies, or a reason for no plan. No prediction certifies visibility, correspondence, millimetre accuracy or safe whole-arm clearance. The same query ID/content is idempotent. Do not repeat queries without changing the failed approach. Read the current three images before deciding; account for both motion steps and waiting holds.
- Select action={request_id,mode:"observe",plan_id,steps,reason,assessment} to execute that exact short segment. No candidate_id/edit/target fields. Existing task binding, assessment and enabled review guard (including cumulative wrist rotation) apply. The moving arm preserves its grip; the other arm holds its latest pose and grip. Workspace, per-row rate, local correction and remaining native/observation budgets are checked. Rechecking after holds can reject a stale plan; there is no timer that cancels your turn. One plan is single-use, including partial/unknown delivery. Return requires a new explicit motion, not automatic reversal.
- The next state reports actual execution, tracking and hand-eye residuals, and geometric proxies on a fresh synchronous capture. Observation benefit remains unverified until you inspect the target in current RGB; report occlusion/loss/uncertainty honestly. Do not mark a leaf complete from the motion receipt or proxy. Planned chart points never enter STMem as observations. Requery WAM after observation motion; its previous candidate is invalid. Context reset retires unexecuted view plans; query anew.
<!-- active-view:end -->

<!-- configured-execution-limits:start -->
Packaged RoboDojo legacy SKILL correction-target and row-rate fragments are explicitly marked for host rendering from the effective ReviewMethod limits. Only these marked fragments are rendered; task text, native robot control descriptions and custom unmarked numerical content are not rewritten. Unknown or incomplete marked fragments fail preparation. Default rendered numerical wording is preserved. The same effective method limits supply action validation, teacher step descriptions and Memory state_context.constraints.mode_limits; partial fixtures without a method retain the configuration fallback. The optional even_eef guard note references those current limits without assuming fixed rates, and insufficient steps may leave the requested target unreached. Fresh and independently rebuilt/reset conversations use the already-rendered teacher prompt. This is a description-consistency repair, not a cap increase, controller change, physical-arrival guarantee or Memory/TaskTree policy change. This documentation region is excluded from ordinary model-visible interaction text to avoid duplicate instructions.
<!-- configured-execution-limits:end -->

<!-- provider-delivery:start -->
Offline Codex delivery diagnostics (not an LLM instruction or recovery mechanism): failure records may carry versioned `oeh.codex-turn-delivery.v1` metadata scoped to local transport. It allowlists the current thread/turn, start acknowledgement, received matching terminal event identity/status/error code, explicit terminal thread match and whether a successful local result was delivered. Metadata is cleared before every attempt/account transition; no start acknowledgement or no terminal event remains explicit unknown, not inferred from message text. Absent terminal thread IDs retain their existing compatibility behavior and are separately marked as not explicitly thread-matched. No reasoning, native_items, credentials, arbitrary provider messages or physical-execution conclusions enter this metadata. Context stage_failure copies only the validated public fields to the existing delivery_unknown journal, keeps the controller broken and preserves its fail-closed behavior. No retry, new thread, reset, ordinary packet field, model call or Native action is added. An independent opt-in reconstruction mechanism must prove committed execution/auxiliary boundaries and use a durable bounded transition; this diagnostic alone authorizes none. This region is excluded from ordinary model-visible interaction text.

Host-only provider reconstruction (`review.provider_reconstruction`, absent/false by default) is implemented for planner/Python/Codex/stage-reset/negotiated WAIT with one attempt and one durable rebuild per episode. A matching accepted responseStreamDisconnected failed terminal without a delivered result must equal current transport metadata. Generic EOF/other, quota/auth, unknown motion/auxiliary commits, exhausted Native cap/existing execution deadline and enforced token budgets are ineligible. NativeGateway authorization/receipt/action hashes, ActionHistory and committed Memory must agree at one unchanged observation; operator actor/lease liveness remains a separate deployment proof. Seal the old process/queue, inherit the committed earlier execution-retention window, and build an independently decodable seed with dated unconfirmed public INPUT (never the failed answer). Preserve consumed after_action/WAM results and historical failures/unknown usage; new epoch retires old Code authority. A new process/thread/call with the same account/model must deliver and durably confirm its new terminal before ordinary validation and Kernel admission. No confirmation-only model turn or replay occurs. Preflight cancellation retains and joins the worker and closes any late child before cleanup returns. This code is default OFF, not deployed into frozen447/fa2; controlled Python-peer/real-Kernel tests do not establish Native/real-provider recovery. No model action/schema or normal prompt is added; this region remains excluded from ordinary instructions.
<!-- provider-delivery:end -->

<!-- active-view-acquisition:start -->
The experimental planner active_view.allow_acquisition_progress flag defaults false. When explicitly enabled, a coverage query may additionally offer a bounded zero-current-coverage acquisition proposal. All declared aiming-chart hypotheses must remain more than5cm in front of both camera poses and strictly improve optical bearing and exact zero-skew pinhole-frustum angular gap beyond fixed numerical slack. Existing positive-coverage proposals retain priority. Only such new replies/artifacts carry purpose=bounded_acquisition_progress and visibility=unknown; this does not establish visibility, metric accuracy, physical empty-hand state or collision safety. Querying never moves an arm. Normal explicit observe selection, exact grip preservation, freshness/binding checks, current row/correction/native limits and the existing episode observation budget still apply. No automatic multi-hop plan, release, new model call, static prompt block or STMem/SemMem fact is introduced; default model-facing instructions and ordinary plans remain unchanged. This documentation-only region is excluded from ordinary initial context.
Offline encoding consistency update: active-view generation validates the actual float32 command rows with the same rate checker as observe admission. A fixed finite inward numerical sequence may produce a smaller encoded candidate, otherwise generation fails closed. Original execution thresholds, local total caps, bounds, budgets and exact grip/other-arm preservation remain in force; optical proxies use the final encoded endpoint. This fixes numerical proposal rejection, not physical visibility or accuracy. No new model instruction, field, call, recovery, Memory fact or frozen H2 change is introduced.
<!-- active-view-acquisition:end -->

<!-- geometry-query:start -->
`query_geometry` is an optional read-only CPU tool for 1–4 explicitly selected ORIGINAL RGB pixels `[u,v]`, identified by public camera name. Use the current request_id, observation_id and stmem_scene_frame.frame_id as scene_frame_id, plus a unique query_id and reason. The strict source profile requires reported numeric-state and execution identity; legacy producers without them, including the current shared b99 service, return unavailable. Deployment requires a new isolated modern producer, never a hot upgrade of a frozen cohort. Host resolves the current committed capture, cached predicted depth, exact pixel affine and public calibration; never supply paths, calibration, model hashes or hidden state. Existing Memory auxiliaries may accompany this action and run first; the final task_binding must match the current prepared leaf. Query consumes one existing auxiliary-only slot, does not execute motion, call another model, write Memory facts or authorize a robot action.

Replies bind one immutable source definition shared by at most four points. The reference camera uses the depth actually published to STMem; other available views use their cached raw predictions. Outside/invalid/discontinuous/unsupported patches or stale/unavailable captures explicitly return no surface point. Raw confidence, supporting-view counts, local patch spread and projected residuals are NOT calibrated accuracy, verified same-point correspondence or collision/visibility certificates. Predicted surface points are not semantic object centers, insertion axes, grasp/contact TCPs or verified landmarks. Treat absent views/support as unknown; no depth fallback or extra inference is triggered. A new observation invalidates the current handle. After reset, previously returned points remain historical at their source capture/time; never relabel them current or replay their tool action automatically.
<!-- geometry-query:end -->

<!-- planner-code:start -->
Optional primary inline Coder primitive: `mode=code` executes one explicit bounded EEF IR sequence through the SAME planner/Kernel motion owner, without querying another model. It is useful for a short known multi-waypoint segment within the current prepared leaf. Use request_id, candidate_id=null, assessment, reason, total steps, and program={schema:"oeh.eef-ir.v1",allowed_arms,commands,evidence_refs,assumptions}. Each command is {kind:"eef_target",arm,steps,target:{position,quaternion_wxyz,gripper:"keep"|"open"|"closed"}}; positions are absolute public EEF/link6 world metres and wxyz orientations, not inferred TCP poses. No arbitrary Python, files, loops, sensing, helper calls or hidden operations are supported.

One to four sequential commands must total exactly the declared steps, at most min(4,current correction_max_steps) and remaining Native budget. ALL targets remain inside the INITIAL measured correction translation/rotation envelope; the allowance does not renew per segment. Existing workspace/per-row speed limits still apply. Segments track from the actual last EMITTED command endpoint, which may not reach its requested target. Idle arms retain their previous commanded pose; unowned arms retain their initial public pose. `keep` preserves the exact fractional previous grip command, `open` commands1, and `closed` uses the current configured close/hold-grip semantics. Compiler completion only proves a valid command sequence; neither endpoint reaching nor acknowledged rows proves physical tracking, contact, grasp, placement or task completion.

The host freezes the program, source public state/capture/step/leaf/revision/context epoch/grip ledger and compiled rows. Actual admission revalidates/recompiles all of it. Only the existing Native tickets/receipts determine the executed prefix. A stale/closed/recovering source or unknown delivery does not grant permission to rerun. Stop at semantic/contact uncertainty boundaries and observe before choosing the next segment; no extra episode steps are granted. TaskTree completion/counterevidence/repair and STMem facts remain under their existing contracts. Reset retains only historical claims/acknowledged execution evidence, never a reusable execution capability; choose a fresh explicit program after recovery. Existing after_action query_wam/reset may follow a fully confirmed code action, with no automatic subsequent motion.
<!-- planner-code:end -->

<!-- planner-python-cell:start -->
When enabled, `action={kind:"python_cell",cell_id,code,row_budget}` requests one persistent Python computation cell. `row_budget` is an explicit total0..4 Native rows, not an extra allowance; every EEF primitive is also bounded by the current correction limits, row speed and original episode cap. Use unique cell IDs. Each new cell consumes one existing auxiliary-call slot for this decision, shared with query_wam and other auxiliary-only rounds. At exhaustion choose an ordinary EEF/Code/WAM motion; no fallback executes automatically. `after_action` must be[]. Normal auxiliary updates and prepared leaf binding apply once to the delivered envelope; cells cannot write Memory, complete/replan nodes, query models or access simulator/GT/joints/files/network.
The restricted Python namespace supports variables, `def`, loops and bounded JSON results. Available robot calls are `robot.public_state()`, `robot.eef_target(arm,position,quaternion_wxyz,steps=1,gripper="keep",assessment=...)`, and `robot.hold(assessment=...)`. EEF positions use the current action_limits frame (RoboDojo env_relative_world, meters); quaternions use wxyz. This is the configured link6 end-effector, not a measured grasp TCP. Each primitive assessment uses the same complete assessment schema as ordinary primary robot actions. Each motion waits for the existing Kernel receipt and a NEW committed post-observation before code resumes. Targets stay within the INITIAL cell correction envelope; restarting primitives never renews it. `keep` preserves the exact previous grip command. `public_state` contains EEF pose/previous grip commands, not object/contact/grasp success.
A cell result, known command receipt or returned pose does not verify physical effect or task completion. Use the next primary decision with current images/Memory to assess progress. Code, compiled rows and opaque variables are host audit artifacts, not reusable action capabilities after reset. Reset/reconstruction, leaf/revision/config changes and close retire the worker and its authority; only dated results and known receipts remain. Unknown Native delivery is never replayed. Worker-only compute failure at a proved acknowledged/no-pending physical boundary returns a cell error; physical uncertainty fails closed. Python restrictions and resource limits are not an OS security sandbox. This v1 is limited to four total rows and supplies no longer-horizon efficiency guarantee.
<!-- planner-python-cell:end -->

<!-- planner-python-cell-long:start -->
Long cells (configured total up to {rows} Native rows): the whole `row_budget` is reserved against the remaining original Native rows when the cell starts and is never renewed by a later primitive, a restarted worker or a new cell ID. Each single EEF primitive still has at most the current per-command correction cap, and every target stays within the INITIAL cell correction envelope, so a longer cell is a longer stay inside the same corridor, not a longer spatial transit. Numeric EEF feedback cannot verify object/contact progress or cross a leaf boundary; end the cell and use the next primary decision with current images at any semantic or verification boundary. Every intermediate post-observation is still added to your context, so a long cell does not by itself save input tokens.
<!-- planner-python-cell-long:end -->

<!-- q2-experience:start -->
## Q2 versioned exploration experience (opt-in)

Exploration evidence, candidate revisions and physical validation are separate records. Only development evidence
may support experience. Frozen experience is read-only during scoring, and a new episode has no writable
exploration session. A verified lesson requires recorded checks against actual observations/receipts; LLM belief
or an issued command alone is insufficient. Here verified means that a specified measured-observation predicate
held after a referenced execution receipt in that development attempt; it does not certify task completion,
causal benefit or transfer to another scene. No reliable lesson is a valid outcome. Scope, applicability and
unverified hypotheses remain explicit. No autonomous SemMem optimization or helper LLM is introduced by the
offline exploration tooling. Generation and evaluation still require their own authorized runtime.

When exploration_probe is present, this is a development exploration attempt. Its objective, tentative diagnosis,
proposed recovery and observation check guide your existing Review actions: inspect the current evidence, try the
bounded intervention only when applicable, then inspect subsequent observations against the stated check. A
diagnosis is a hypothesis, not a fact. Do not claim an intervention occurred unless its execution receipt supports
it; unmet preconditions or an unobservable check remain unresolved. Keep normal action/schema/guard/budget rules.
The probe adds no reset, code execution, note-writing tool or auxiliary model call. Revisions are submitted through
the separate audited exploration protocol after the attempt. Scoring configurations must omit exploration_probe
and read only the frozen experience selected for that condition.
<!-- q2-experience:end -->

<!-- decision-refs:start -->
## Decision references (opt-in)

Every answer carries `decision_refs`. When the preconditions of a delivered experience note hold in the current
observation, or you call a rescue function defined by an earlier python_cell, list it (`kind` experience_note with
its `note_id`, or rescue_function with the function name) and say in `why_applicable` which observed fact makes it
apply; then follow the note or call the function. Otherwise answer `[]`. A note's `not_applicable` case excludes it.
Listing a note is a claim about this decision, not evidence that the lesson holds or helped; verify progress from
later observations as usual. The list changes no action, Memory update or budget.
<!-- decision-refs:end -->

<!-- planner-python-cell-locate:start -->
Inside a cell, `robot.locate(text_prompt, camera="cam_head", min_score=0.2)` segments the named object with SAM3 in that public RGB view and estimates its geometry from the other colour views and the public EEF state. It executes no motion, uses no Native row and writes no Memory. It sees only the current RGB images and EEF pose/grip state, never depth, segmentation or simulator object state. The result (`found`, `score`, `area_px`, `centroid_rc`, and when measurable its 3D geometry, otherwise `geometry_error`) is an estimate from images: use it to compare object state before and after a rescue, not as proof of task progress or success.
<!-- planner-python-cell-locate:end -->

<!-- planner-wam-default:start -->
OpenWAM leads in this configuration; code only rescues. At each decision first `query_wam` for the current subgoal and inspect the returned rows against the current images. If the proposal is reasonable, execute it with `mode="wam"` and that exact candidate_id; this is the default. Only when you judge the proposal unreasonable (name the observed reason, e.g. a slipping grasp or a target off the object), rescue with one `python_cell`: a bounded motion, checked before and after with `robot.locate` when it is available. After the cell returns, go back to `query_wam` at the next decision; do not keep control in code. A rescue whose check failed is reported in the next assessment, not repeated unchanged. Use eef/home/hold only when neither OpenWAM nor a rescue applies.
<!-- planner-wam-default:end -->

<!-- review-judgement:start -->
## Chunk judgement (recorded only)

Every answer carries `judgement`, your judgement of the current fresh OpenWAM proposal on the current observation. The
host records it and executes nothing from it: the decision you answer with (`mode` and its fields) is what happens.
Answer each field separately; they are different questions.

- `risk_before`: before execution, how likely this proposal is to cause an error: `low`, `medium` or `high`.
- `error_after`: whether you expect the task to be in error after this proposal runs as proposed (wrong object, grasp
  missing the object, object released before it is in place, wrong placement, end effector off the object, no effective
  motion, repeating the same motion, motion that undoes finished work). An error is not yet a reason to step in.
- `recoverable`: if `error_after`, whether OpenWAM would get out of that error by itself on its later proposals, without
  anyone intervening (`yes` or `no`); `not_applicable` exactly when `error_after` is false.
- `intervene`: whether this moment needs intervention beyond OpenWAM. An error OpenWAM recovers from alone does not;
  answer true only when you expect no recovery without help.
- `error_type`: the error you expect, `none` exactly when `error_after` is false.
- `reason`: one or two sentences naming the observed fact behind these answers.

Base these on what you can observe now; never claim hidden evaluator state.
<!-- review-judgement:end -->

<!-- review-rescue:start -->
## Rescue cell

`judgement.intervene` is no longer recorded only: it decides whether you may step in with one rescue cell, a small Python
function the harness runs on the robot in place of this proposal. The packet's `rescue_cell` says whether one is available.

While `rescue_cell.available` is true:

- `intervene: false`: answer with `student`, `edit`, `eef` or `home` as usual.
- `intervene: true`: answer with `mode: "rescue"`, `steps` = the rows the cell may use (1..`rescue_cell.max_rows`), a `reason`
  and `rescue: {"code": "..."}`. Like any takeover it needs `execution_status: failed` or `intent_status: misaligned`.
  Every other answer has `rescue: null`. `edit` and `target` are ignored.

When `rescue_cell.available` is false (`unavailable_reason` says why), answer `intervene` as your judgement; no cell starts.

The code defines `def rescue(api):` and nothing that runs by itself. No imports, classes or private names; only plain
Python (`.append`, `.get`, `.copy`, `.items`, `.keys` and `.values` are the only other attributes) and these calls:

- `api.state()`: `{"native_step", "eef": {"left": {"position", "quaternion_wxyz", "gripper_command", "gripper_opening"},
  "right": {...}}, "initial_eef", "remaining_rows"}`. Poses and grippers only: no images and no object positions. Plan from
  what you see now, before you write the code. `gripper_opening` is measured (1 open, 0 shut); after a close command it takes
  about 8 rows to settle, near 0 on nothing and above it on something held.
- `api.eef_target(arm, pose, gripper="keep")`: one row toward `pose = {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}`
  for `arm` (`"left"` or `"right"`); `gripper` is `"keep"`, `"open"` or `"closed"`. The other arm holds. Each row moves at
  most `row_max_translation_m` and `row_max_rotation_rad` toward the pose, so call it again to arrive.
- `api.hold(n=1)`: hold both arms for `n` rows (at most `correction_max_steps`).

Each motion call returns only once its rows have run, with `{"status": "known_receipt", "executed_rows", "native_step",
"state", "physical_effect_verified": false}` for the latest observation. A receipt says the rows ran, not that they worked.
A refused call raises `RuntimeError` and moved nothing; catch it to stop cleanly. `eef_target` targets stay within
`rescue_cell.envelope` of where the arm was when the cell started, and the cell's rows never exceed `steps`; neither renews.

Whatever `rescue` returns (small JSON values) comes back to you. When the cell ends, for whatever reason, control returns to
OpenWAM: the next packet has a fresh proposal on the latest observation and `rescue_cell.last_result` (`status`:
`completed`, `error`, `expired` or `unknown`; `acknowledged_rows`; `value`; `output`). There is no retry within a decision, and
no further cell until OpenWAM has run. A cell that moved nothing returns its result in the correction message for the same
packet, and you answer again without a cell. `status: unknown` means the delivery of the last motion is not known: judge
only from the current views and poses. Report in your next assessment whether the rescue worked; never assume it did.
<!-- review-rescue:end -->
<!-- review-rescue-progress:start -->
## Progress after a rescue

Every `mode: "rescue"` answer also has `rescue.watch`, the one effect this cell should have, which the harness measures from
the head camera before and after it: `{"object": "the words for one object, as you would point at it", "expect": ..., "target":
null, "arm": null}`, with `expect` one of:

- `moved`: the object's centre moves on the table.
- `toward`: it moves closer to `target`, `[x, y]` in the same frame as the EEF poses.
- `lifted`: it rises.
- `held`: `arm` (`"left"` or `"right"`) has closed on something, by the measured gripper opening. A closing gripper settles after
  about 8 rows: hold until then, or this reads `unknown`.

Name one small, distinct object by its colour and shape. Large containers, and one of several identical objects, measure badly.

A rescue's next packet has `rescue_cell.last_result.progress`: `verdict` (`advanced`, `not_advanced` or `unknown`), `why`, and
the estimates behind them. They come from images: a wrong segmentation gives a wrong verdict, and `unknown` means the measurement
was missing or did not hold together. Weigh it against what you see. A rescue that did not advance is not retried by itself:
OpenWAM runs first.

Inside the cell, `api.locate(text, camera="cam_head", min_score=0.2)` measures an object on the latest observation and moves
nothing: `{"found", "score", "center_xyz", "top_z", "height_m", "length_m", "width_m", "long_axis_deg", ...}`, or
`{"found": false}`, or a `geometry_error`. It is an estimate, it takes seconds, and it raises `RuntimeError` when the measurement
fails.
<!-- review-rescue-progress:end -->
