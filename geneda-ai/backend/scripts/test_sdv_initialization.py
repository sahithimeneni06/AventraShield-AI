import os
import sys
import pandas as pd

def main():
    print("========================================")
    print("SDV INITIALIZATION HEALTH CHECK")
    print("========================================")
    try:
        from sdv.lite import SingleTablePreset
        from sdv.metadata import SingleTableMetadata
        print("Import SDV: SUCCESS")
    except Exception as e:
        print(f"SDV_INITIALIZATION_FAILED: {e}")
        return

    try:
        # Create minimal mock metadata and synthesizer
        metadata = SingleTableMetadata()
        metadata.add_column('id', sdtype='id')
        metadata.set_primary_key('id')
        
        synthesizer = SingleTablePreset(
            metadata,
            name='FAST_ML'
        )
        print("SDV_INITIALIZATION_SUCCESS")
    except Exception as e:
        print(f"SDV_INITIALIZATION_FAILED: {e}")

if __name__ == "__main__":
    main()
