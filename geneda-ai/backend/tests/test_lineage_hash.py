import os
import sys
import pandas as pd
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.hash_utils import compute_df_hash, compute_file_hash
from text_to_synthetic.validators import finalize_dataset
from text_to_synthetic.models import DatasetSpecification, ColumnSpec, DatasetSchema, UnderstandingSpec

def test_deterministic_hashing():
    data = {
        "id": [1, 2],
        "amount": [10.50, 12.00],
        "status": ["Completed", "Pending"]
    }
    df = pd.DataFrame(data)
    
    spec = DatasetSpecification(
        schema=DatasetSchema(
            columns=[
                ColumnSpec(name="id", semantic_type="identifier", data_type="integer"),
                ColumnSpec(name="amount", semantic_type="numerical", data_type="float"),
                ColumnSpec(name="status", semantic_type="categorical", data_type="string")
            ]
        ),
        constraints=[],
        understanding=UnderstandingSpec(domain="test", entities=[])
    )
    
    final_df = finalize_dataset(df, spec)
    df_hash = compute_df_hash(final_df)
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "test.csv")
        final_df.to_csv(file_path, index=False, lineterminator="\n")
        file_hash = compute_file_hash(file_path)
        
        assert df_hash == file_hash, f"Hash mismatch: DF={df_hash}, FILE={file_hash}"
        print("test_deterministic_hashing PASSED")
    
def test_column_reordering_with_finalize():
    data1 = {"id": [1], "amount": [10.5], "status": ["Pending"]}
    data2 = {"status": ["Pending"], "id": [1], "amount": [10.5]}
    
    df1 = pd.DataFrame(data1)
    df2 = pd.DataFrame(data2)
    
    spec = DatasetSpecification(
        schema=DatasetSchema(
            columns=[
                ColumnSpec(name="id", semantic_type="identifier", data_type="integer"),
                ColumnSpec(name="amount", semantic_type="numerical", data_type="float"),
                ColumnSpec(name="status", semantic_type="categorical", data_type="string")
            ]
        ),
        constraints=[],
        understanding=UnderstandingSpec(domain="test", entities=[])
    )
    
    assert compute_df_hash(df1) != compute_df_hash(df2)
    
    final_df1 = finalize_dataset(df1, spec)
    final_df2 = finalize_dataset(df2, spec)
    
    assert compute_df_hash(final_df1) == compute_df_hash(final_df2)
    print("test_column_reordering_with_finalize PASSED")

if __name__ == "__main__":
    test_deterministic_hashing()
    test_column_reordering_with_finalize()
    print("ALL TESTS PASSED")
