"""Native dispatcher hook for a separately registered guarded Dojo profile."""
from pi05_dispatch_receipts import digest


def install(env, receipts, originals):
    model_call, dispatch = originals['model_call'], originals['dispatch']

    def guarded_dispatch(*args, **kwargs):
        options = dict(kwargs)
        commands = options.pop('actions_list', args[0] if args else None)
        ids = options.pop('env_idx_list', args[1] if len(args) > 1 else None)
        if len(args) > 2 or not isinstance(commands, (list, tuple)) or len(commands) != 1 or list(ids) != [0]:
            raise ValueError('guarded execution supports one registered environment')
        before = int(env.take_action_cnt[0])
        selected = model_call(func_name='execution_select', obs={
            'proposed_command':commands[0], 'before_counter':before})
        receipts.attest_effective_next(selected)
        # This is the only native command issue. Never retry it after uncertainty.
        result = receipts.dispatch(dispatch, actions_list=[selected['command']], env_idx_list=ids, **options)
        after = int(env.take_action_cnt[0]); delta = after-before
        if delta not in (0, 1):
            raise RuntimeError('unknown native consumption; do not retry command')
        ack = model_call(func_name='execution_ack', obs={
            'effective_wire_hash':digest(selected['command']), 'before_counter':before,
            'after_counter':after, 'executed':bool(delta)})
        if ack.get('acknowledged') is not True or ack.get('chunk') != selected['chunk'] or ack.get('index') != selected['index']:
            raise RuntimeError('execution receipt uncertain; do not retry command')
        return result

    env.take_action_batch = guarded_dispatch
    return lambda: model_call(func_name='execution_close')
