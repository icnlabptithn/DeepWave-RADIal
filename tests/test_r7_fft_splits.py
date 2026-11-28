import pytest
from scripts.r7_fft_matched_splits import export_ids,get_matching_subset

def test_fft_split_export_rejects_partial():
    with pytest.raises(RuntimeError,match='unexpected IDs'):
        export_ids([{'frame_id':'000001','split':'train','difficulty':'0'}])

def test_external_fft_dataset_exact_index_mapping():
    class DS:
        sample_keys=[100,200,300]
    assert get_matching_subset(DS(),['000200','000100'])==[1,0]
    with pytest.raises(RuntimeError,match='missing'):
        get_matching_subset(DS(),['000999'])
