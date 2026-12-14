import numpy as np
import pytest
from synthetic import disk

from cellroi import pipeline
from cellroi.fusion import adaptive_extract
from cellroi.refine import Frame
from cellroi.tracker import TrackerCfg, track_sequence

F2 = dict(seed=0.575, low=0.35, level=3)


def test_marker_extraction_keeps_two_confident_regions_and_drops_weak_ones():
    shape = (200, 300)
    fg = disk(shape, (100, 70), 30) | disk(shape, (100, 180), 30) | disk(shape, (100, 260), 20)
    mp = np.zeros(shape, np.float32)
    mp[disk(shape, (100, 70), 15)] = 0.95
    mp[disk(shape, (100, 180), 15)] = 0.95
    mp[disk(shape, (100, 260), 12)] = 0.60  # below the acceptance level
    labels = adaptive_extract(mp, fg, F2)
    assert sorted(np.unique(labels)) == [0, 1, 2]


@pytest.mark.parametrize("contact_pu, pg_value, added", [
    (0.95, 0.99, True),    # confident contact: mean (Pu + Pg) / 2 = 0.52 passes
    (0.95, 0.90, False),   # confident contact: mean 0.475 is rejected
    (0.60, 0.90, True),    # uncertain contact (strip median < 0.75): the whole component is accepted
])
def test_v12_only_adds_pixels_to_existing_instances(contact_pu, pg_value, added):
    shape = (120, 160)
    labels = np.zeros(shape, np.int32)
    labels[disk(shape, (60, 40), 20)] = 1
    labels[disk(shape, (60, 120), 20)] = 2
    pu = np.where(labels > 0, contact_pu, 0.05).astype(np.float32)
    pg = np.where(labels > 0, 0.95, 0.05).astype(np.float32)
    pg[55:65, 58:75] = pg_value   # touches instance 1 only
    pg[5:15, 5:15] = pg_value     # touches nothing
    out, _ = Frame(labels, pu, pg, np.zeros(shape, np.float32)).run("V12")
    np.testing.assert_array_equal(out[labels > 0], labels[labels > 0])
    assert set(np.unique(out)) == {0, 1, 2}
    assert (np.count_nonzero(out == 1) > np.count_nonzero(labels == 1)) == added
    assert np.count_nonzero(out == 2) == np.count_nonzero(labels == 2)
    assert not out[5:15, 5:15].any()


def test_field_of_interest_filter():
    labels = np.zeros((300, 300), np.int32)
    labels[5:30, 5:30] = 1        # completely outside
    labels[20:80, 100:140] = 2    # crosses the border of the field: kept whole
    labels[150:180, 150:180] = 3
    out = pipeline.foi_filter(labels, 50)
    assert set(np.unique(out)) == {0, 2, 3}
    np.testing.assert_array_equal(out == 2, labels == 2)


def test_tracking_keeps_ids_and_splits_gaps():
    def frame(x, present=True):
        a = np.zeros((200, 200), np.int32)
        a[disk(a.shape, (50, x), 15)] = 1
        if present:
            a[disk(a.shape, (150, x), 15)] = 2
        return a

    out, tracks, _ = track_sequence({0: frame(50), 1: frame(56), 2: frame(62, False), 3: frame(68)}, None, TrackerCfg())
    assert out[0][50, 50] == out[1][50, 56] == out[3][50, 68]
    for label, (begin, end, parent) in tracks.items():
        assert parent == 0
        assert [t for t in out if (out[t] == label).any()] == list(range(begin, end + 1))


def test_size_floor_rule():
    probability = np.zeros((300, 300), np.float32)
    probability[50:100, 50:100] = 0.9  # 2500 px
    floor, estimate, ratio = pipeline.size_floor([probability], dict(floor=1000.0, typical=5000.0))
    assert estimate == 2500 and ratio == 0.5 and floor == 500.0
