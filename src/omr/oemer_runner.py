import os
import subprocess
import shutil
import music21

class OemerRunner:
    def __init__(self, output_dir="data/piano_sheet/raw_musicxml", env_name="oemer_env"):
        self.output_dir = output_dir
        self.env_name = env_name
        os.makedirs(self.output_dir, exist_ok=True)
        
    def process_images(self, image_paths: list[str], base_name: str) -> str:
        """
        Runs oemer on a list of images via conda subprocess,
        merges the resulting musicxmls, and returns the final path.
        """
        out_dir = os.path.abspath(self.output_dir)
        mxl_files = []
        
        for i, img_path in enumerate(image_paths):
            abs_img = os.path.abspath(img_path)
            img_basename = os.path.splitext(os.path.basename(abs_img))[0]
            out_file = os.path.join(out_dir, f"{img_basename}_oemer.musicxml")
            
            oemer_exe = r"C:\Users\Lenovo\anaconda3\envs\oemer_env\Scripts\oemer.exe"
            conda_cmd = f"\"{oemer_exe}\" \"{abs_img}\" -d -o \"{out_file}\""
            print(f"Processing {img_basename} with Oemer...")
            
            # Inject Library\bin into PATH because CuDNN dynamically loads ops_infer and strictly uses PATH
            env = os.environ.copy()
            env["PATH"] = r"C:\Users\Lenovo\anaconda3\envs\oemer_env\Library\bin;" + env.get("PATH", "")
            
            try:
                subprocess.run(conda_cmd, shell=True, check=True, capture_output=True, text=True, env=env)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Oemer failed on {img_path}.\nStdout: {e.stdout}\nStderr: {e.stderr}")
                
            if os.path.exists(out_file):
                mxl_files.append(out_file)
            else:
                # Oemer might have ignored the filename and just used directory or default name
                default_name = os.path.join(out_dir, img_basename + ".musicxml")
                if os.path.exists(default_name):
                    os.rename(default_name, out_file)
                    mxl_files.append(out_file)
                else:
                    raise FileNotFoundError(f"Oemer completed but {out_file} was not found.")
                    
        if not mxl_files:
            raise RuntimeError("No MusicXML files were generated.")
            
        final_path = os.path.join(out_dir, f"{base_name}_oemer.musicxml")
        
        if len(mxl_files) == 1:
            if mxl_files[0] != final_path:
                shutil.copy(mxl_files[0], final_path)
            return final_path
            
        # Merge multiple pages using music21
        print(f"Merging {len(mxl_files)} pages into a single score...")
        combined = music21.converter.parse(mxl_files[0])
        for mxl_file in mxl_files[1:]:
            mxl_score = music21.converter.parse(mxl_file)
            for i, part in enumerate(mxl_score.parts):
                if i < len(combined.parts):
                    combined_part = combined.parts[i]
                    for m in part.getElementsByClass('Measure'):
                        combined_part.append(m)
                        
        combined.write('musicxml', fp=final_path)
        
        return final_path

if __name__ == "__main__":
    import time
    
    test_images = [
        "data/piano_sheet/image/Mo_1.jpg",
        "data/piano_sheet/image/Mo_2.jpg",
        "data/piano_sheet/image/Mo_3.jpg"
    ]
    
    print(f"--- Testing OemerRunner on {len(test_images)} images ---")
    start = time.time()
    
    runner = OemerRunner(output_dir="data/piano_sheet/raw_musicxml")
    try:
        output_file = runner.process_images(test_images, base_name="Mo_Test")
        print(f"Success! Time taken: {time.time() - start:.2f} seconds")
        print(f"Final output saved to: {output_file}")
    except Exception as e:
        print(f"Failed: {e}")
