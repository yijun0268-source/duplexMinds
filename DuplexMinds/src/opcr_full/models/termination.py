"""Text EOS closes speech; the independent function channel may start later."""


def eos_ready(frame, audio_end, last_eos, last_function, grace_frames, *, active=False,
              queued=False, awaiting_result_end=False):
    if last_eos is None or active or queued or awaiting_result_end:
        return False
    return frame >= max(audio_end, last_eos + grace_frames, last_function + grace_frames)


def overlap_fits(begin_sample, end_sample, horizon_samples, reply_reserve_frames):
    """Do not inject optional speech that leaves no room to hear and answer it."""
    return 0 <= begin_sample < end_sample and end_sample + 1280 * reply_reserve_frames <= horizon_samples
