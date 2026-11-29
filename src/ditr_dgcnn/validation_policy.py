"""Training hooks and checkpoint schedule for validation after training."""


def checkpoint_epochs(total_epochs, interval):
    if type(total_epochs) is not int or total_epochs < 1:
        raise ValueError('total_epochs must be positive')
    if type(interval) is not int or not 1 <= interval <= total_epochs:
        raise ValueError('validation interval must be between 1 and total_epochs')
    return sorted(set(range(interval, total_epochs + 1, interval)) | {total_epochs})


def supervised_hooks(interval=0, transfer=False, encoder_path=None):
    hooks = [dict(type='CheckpointLoader', strict=True)]
    if transfer:
        hooks.append(dict(type='CachedEncoderLoader', path=encoder_path))
    hooks += [dict(type='IterationTimer', warmup_iter=2), dict(type='InformationWriter')]
    if interval:
        hooks += [dict(type='DeferredSemSegEvaluator', interval=interval),
                  dict(type='CheckpointSaver', save_freq=interval)]
    else:
        hooks += [dict(type='SemSegEvaluator'), dict(type='CheckpointSaver')]
    return hooks
