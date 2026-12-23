"""Check relocated first-test artifacts without opening test.csv or rerunning test."""
from .data_io import ROOT
from .result_contract import read_json
from .reproduce import file_hash

def main():
    folder=ROOT/"results/final_test/frozen_v1"
    manifest=read_json(folder/"frozen_models.json")
    locations=read_json(folder/"relocations.json")
    for item in manifest["models"]:
        directory=ROOT/locations[item["result_dir"]]
        for name, expected in item["sha256"].items():
            assert file_hash(directory/name)==expected,(directory,name)
        print("frozen artifact unchanged:",item["model_id"],item["run_id"])
    results=read_json(folder/"results.json")
    assert results["evaluation_id"]==manifest["evaluation_id"]
    assert results["sample_count"]==397
    print("PASS: first-test record preserved; test.csv not opened")

if __name__=="__main__":main()
