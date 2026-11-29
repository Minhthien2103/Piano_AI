import os
import subprocess

class ClarityOMRRunner:
    def __init__(self, output_dir="data/piano_sheet/raw_musicxml", fast_mode=True):
        self.output_dir = output_dir
        self.fast_mode = fast_mode
        self.clarity_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "Clarity-OMR"))
        
        os.makedirs(self.output_dir, exist_ok=True)

    def process_image(self, image_path: str) -> str:
        """
        Runs Clarity-OMR on the given image/PDF path 
        and returns the path to the generated MusicXML file.
        """
        image_path = os.path.abspath(image_path)
        out_dir = os.path.abspath(self.output_dir)
        
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        # Append _clarity to distinguish from audiveris outputs
        output_file = os.path.join(out_dir, f"{base_name}_clarity.musicxml")
        
        # Clarity-OMR command
        cmd = [
            "python", "omr.py",
            image_path,
            "-o", output_file,
            "--device", "cpu"
        ]
        
        if self.fast_mode:
            cmd.append("--fast")
            
        try:
            result = subprocess.run(
                cmd,
                cwd=self.clarity_dir,
                capture_output=True,
                text=True,
                check=True
            )
            
            if os.path.exists(output_file):
                return output_file
            else:
                raise FileNotFoundError(f"Clarity-OMR completed but expected MusicXML was not found.\nLogs: {result.stdout}")
                
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Clarity-OMR processing failed.\nError output: {e.stderr}\n{e.stdout}")

if __name__ == "__main__":
    import time
    
    TEST_INPUT_PDF = "data/piano_sheet/benchmark/river_flows_in_you/River-flows-in-you.pdf"
    
    print(f"--- Testing ClarityOMRRunner on {TEST_INPUT_PDF} ---")
    start = time.time()
    
    runner = ClarityOMRRunner(output_dir="data/piano_sheet/raw_musicxml", fast_mode=True)
    try:
        output_file = runner.process_image(TEST_INPUT_PDF)
        print(f"Success! Time taken: {time.time() - start:.2f} seconds")
        print(f"Output saved to: {output_file}")
    except Exception as e:
        print(f"Failed: {e}")
