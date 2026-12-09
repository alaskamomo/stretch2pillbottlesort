# check_camera's pass/fail rules (no robot needed).
from pill_bottle_nodes.check_camera import biggest_gap, rate, stream_problems, throttle_ok


def frames(fps, seconds, start=100.0):
    return [start + i / fps for i in range(int(fps * seconds) + 1)]


def test_steady_stream_passes():
    assert stream_problems(frames(15, 60), 60, "color") == []
    assert abs(rate(frames(15, 60)) - 15) < 0.01


def test_drop_out_and_early_stop_fail():
    ts = frames(15, 20) + frames(15, 40, start=125.0)        # 5 s hole
    assert any("gap" in p for p in stream_problems(ts, 60, "color"))
    assert any("stopped" in p for p in stream_problems(frames(15, 15), 60, "color"))
    assert stream_problems([], 60, "depth") == ["no depth frames at all"]
    assert biggest_gap([1.0]) == 0.0


def test_throttle_needs_color_depth_and_info():
    good = {"color": [1, 2, 3], "depth": [1, 2, 3], "info": [1, 2]}
    assert throttle_ok(good)
    assert not throttle_ok(dict(good, info=[]))
    assert not throttle_ok({"color": [1, 2]})
