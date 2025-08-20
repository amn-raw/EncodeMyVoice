import os, json, argparse
import soundfile as sf
import librosa

def process_dir(input_dir, output_dir, sr_set, manifest_path):
    entries = []
    os.makedirs(output_dir, exist_ok=True)

    for spk in os.listdir(input_dir):
        spk_dir = os.path.join(input_dir, spk)
        if not os.path.isdir(spk_dir):
            continue
        for wav in os.listdir(spk_dir):
            path = os.path.join(spk_dir, wav)
            y, sr = librosa.load(path, sr=None)
            base = os.path.splitext(wav)[0]

            for target_sr in sr_set:
                out_spk = os.path.join(output_dir, spk, str(target_sr))
                os.makedirs(out_spk, exist_ok=True)
                out_path = os.path.join(out_spk, f"{base}_{target_sr}.wav")

                y_res = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
                sf.write(out_path, y_res, target_sr)

                entries.append({
                    "spk": spk,
                    "path": out_path,
                    "sr": target_sr
                })

    with open(manifest_path, "w") as f:
        json.dump(entries, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir")
    parser.add_argument("--output_dir")
    parser.add_argument("--manifest")
    parser.add_argument("--sr_set", nargs="+", type=int)
    args = parser.parse_args()

    process_dir(args.input_dir, args.output_dir, args.sr_set, args.manifest)
