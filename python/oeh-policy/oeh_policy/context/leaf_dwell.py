"""Current planning-leaf residence, not action counts or physical-effect evidence."""
import math


def coordinate(value, *, integer=False):
    if integer:
        return value if type(value) is int and value >= 0 else None
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def model_view(snapshot, packet):
    queues = (snapshot or {}).get('queues', [])
    node_id = queues[-1]['node_ids'][0] if queues and queues[-1].get('node_ids') else None
    node = (snapshot or {}).get('nodes', {}).get(node_id, {})
    if node.get('kind') != 'subgoal' or node.get('is_leaf') is not True:
        return None
    entry = (snapshot or {}).get('current_leaf_entry') or {}
    entry = entry if entry.get('node_id') == node_id else {}
    start_step = coordinate(entry.get('native_step'), integer=True)
    step = coordinate(packet.get('native_step'), integer=True)
    start = coordinate(entry.get('sim_time_s'))
    now = coordinate(packet.get('sim_time_s'))
    return {'node_id': node_id, 'entry_native_step': start_step, 'at_native_step': step,
            'native_steps_in_leaf': step - start_step if start_step is not None and step is not None and step >= start_step else None,
            'start_time_s': start, 'at_time_s': now, 'node_lifecycle_start_time_s': coordinate(node.get('start_time_s')),
            'simulation_seconds_in_leaf': now - start if start is not None and now is not None and now >= start else None,
            'scope': 'planning-leaf residence at this decision; native-step delta includes holds; not retry count, task progress or physical effects'}
