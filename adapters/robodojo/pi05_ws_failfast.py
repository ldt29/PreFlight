"""Deadline for two bounded model calls plus transport and policy overhead."""
def set_request_deadline(model_client, seconds):
    if not isinstance(seconds,(int,float)) or seconds <= 240:
        raise ValueError("transport deadline must exceed both model call timeouts")
    config=model_client._client.config
    config.request_timeout_s=float(seconds)
    return config.request_timeout_s
