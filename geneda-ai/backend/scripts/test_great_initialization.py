import os
import sys

def main():
    print("========================================")
    print("GREAT INITIALIZATION HEALTH CHECK")
    print("========================================")
    try:
        from be_great import GReaT
        print("Import be_great: SUCCESS")
    except Exception as e:
        print(f"GREAT_INITIALIZATION_FAILED: {e}")
        return

    # Attempt to initialize
    try:
        model = GReaT(llm="tabularisai/Qwen3-0.3B-distil")
        print("GREAT_INITIALIZATION_SUCCESS")
    except Exception as e:
        print(f"GREAT_INITIALIZATION_FAILED: {e}")

if __name__ == "__main__":
    main()
