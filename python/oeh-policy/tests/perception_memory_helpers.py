"""Explicit test composition of independent perception and memory components."""
def observe_with_memory(worker, service, request):
    batch = worker.process({**request, 'entity_priors': service.perception_priors()})
    return service.observe(batch, instruction=request.get('instruction'))
