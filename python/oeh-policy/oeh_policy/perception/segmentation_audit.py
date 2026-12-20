"""CPU mask filtering with traceable decisions; detector thresholds stay fixed."""
from contextlib import contextmanager

import numpy as np


def retain_masks(proposals, shape, *, confidence_threshold):
    detections, stages, decisions = [], [], []
    for label, masks, scores in proposals:
        if len(masks) != len(scores):
            raise ValueError('segmentation masks/scores length mismatch')
        row = {'label': label, 'processor_returned': 0, 'shape_rejected': 0,
               'area_rejected': 0, 'duplicate_merged': 0, 'retained': 0}
        for proposal_index, (mask, score) in enumerate(zip(masks, scores)):
            row['processor_returned'] += 1
            mask = np.asarray(mask).squeeze() > .5
            score = float(score)
            trace = {'label': label, 'proposal_index': proposal_index, 'score_uncalibrated': score}
            if not np.isfinite(score):
                raise ValueError('nonfinite segmentation score')
            if mask.shape != tuple(shape):
                row['shape_rejected'] += 1;trace['outcome'] = 'shape_rejected'
            elif mask.sum() < 16:
                row['area_rejected'] += 1;trace['outcome'] = 'area_rejected';trace['mask_pixels'] = int(mask.sum())
            else:
                duplicate = next((i for i, d in enumerate(detections)
                    if (mask & d['mask']).sum() / max(1, (mask | d['mask']).sum()) > .75), None)
                if duplicate is not None:
                    row['duplicate_merged'] += 1
                    # Preserve the competing label as evidence, never create a
                    # second entity or silently promote it to a semantic alias.
                    detections[duplicate]['label_candidates'].append({'label': label, 'confidence': score})
                    trace.update(outcome='duplicate_merged', retained_instance=duplicate)
                else:
                    row['retained'] += 1;trace.update(outcome='retained', retained_instance=len(detections))
                    detections.append({'label': label, 'mask': mask, 'confidence': score,
                                       'label_candidates': [{'label': label, 'confidence': score}]})
            decisions.append(trace)
        stages.append(row)
    return detections, {'schema': 'oeh.segmentation.audit.v1',
        'candidate_scope': 'SAM processor outputs after its confidence filter',
        'pre_confidence_candidates': None, 'confidence_rejected': None,
        'confidence_threshold': confidence_threshold, 'min_mask_pixels': 16,
        'duplicate_iou': .75, 'labels': stages, 'decisions': decisions,
        'label_candidates_are': 'competing_detector_prompts_not_verified_semantics'}


def grounding_probabilities(outputs):
    """Match the pinned SAM processor's presence-adjusted confidence rule."""
    return ((outputs['pred_logits'].sigmoid() * outputs['presence_logit_dec'].sigmoid().unsqueeze(1))
            .squeeze(-1).detach().float().cpu().numpy())


@contextmanager
def observe_confidence_filter(model, threshold):
    """Read scalar diagnostics from the existing forward; never run it twice.

    The inference service serializes access to this model. Restore its exact
    method binding even on model failure. Incompatible instrumentation must not
    turn an otherwise successful inference into a model failure.
    """
    audit = {'status': 'unavailable', 'pre_confidence_candidates': None, 'confidence_rejected': None}
    original = getattr(model, 'forward_grounding', None)
    if not callable(original):
        yield audit
        return
    prior = vars(model).get('forward_grounding')
    had_override = 'forward_grounding' in vars(model)

    def observed(*args, **kwargs):
        outputs = original(*args, **kwargs)
        try:
            probabilities = np.asarray(grounding_probabilities(outputs), dtype=float).ravel()
            if not np.isfinite(probabilities).all():
                raise ValueError('nonfinite grounding probabilities')
            audit.update(status='observed', pre_confidence_candidates=int(probabilities.size),
                         confidence_rejected=int((probabilities <= threshold).sum()),
                         confidence_retained=int((probabilities > threshold).sum()),
                         max_score_uncalibrated=float(probabilities.max()) if probabilities.size else None)
        except Exception:
            audit.update(status='unavailable', reason='grounding_score_instrumentation_incompatible')
        return outputs

    model.forward_grounding = observed
    try:
        yield audit
    finally:
        if had_override:
            model.forward_grounding = prior
        else:
            del model.forward_grounding
