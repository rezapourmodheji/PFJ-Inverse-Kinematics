import pandas as pd
import matplotlib.pyplot as plt

class ProcessLoadMixin:
    def process_load(self, check_load=True):
        subject = self.subject
        tracking_files = list(self.load_dir.glob("*steps.tracking*"))
        tracking_file = self.load_dir / tracking_files[0] if tracking_files else None
        print(f"Found {len(tracking_files)} .tracking files in {self.load_dir}")
        print("Files:", [f.name for f in tracking_files])
        mts_df = pd.read_csv(tracking_file)
        print(f"Loaded MTS data for subject {subject} from {tracking_file}")
        print(mts_df.head())
        
        if check_load:
            # Example: Plot Time vs. Force
            plt.figure(figsize=(10, 6))
            plt.plot(mts_df['Position (mm)'], mts_df['Force(8800MTU2150:Load Cell) (N)'], label='Force')
            plt.xlabel('Position (mm)')
            plt.ylabel('Force (N)')
            plt.title(f'Force over Time for Subject {subject}')
            plt.legend()
            plt.show()
        
        return mts_df['Position (mm)'], mts_df['Force(8800MTU2150:Load Cell) (N)'], mts_df['Total Time (s)']