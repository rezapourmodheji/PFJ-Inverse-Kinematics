import pandas as pd
import matplotlib.pyplot as plt

class PostProcessMixin:
    def postprocess_ik(self, plotdata = True):
        """Post-process the Inverse Kinematics data"""
        print(f"Post-processing inverse kinematics data for {self.name}")

        ik_output = pd.read_csv(self.output_dir / f"{self.model_name}.tab", sep='\t', skiprows=1)
        ik_output.columns = [col.strip() for col in ik_output.columns]  # Clean column names
        cut_off_time = 2.0  # seconds
        ik_output = ik_output[ik_output['Time'] >= cut_off_time]

        if plotdata:    
            # Example: Plot Time vs. Alpha
            plt.figure(figsize=(10, 6))
            plt.plot(ik_output['Time'], ik_output['AlphaTib'], label='AlphaTib')
            plt.plot(ik_output['Time'], ik_output['BetaPat'], label='BetaPat')
            plt.plot(ik_output['Time'], ik_output['GammaTib'], label='GammaTib')
            # plt.plot(ik_output['Time'], ik_output['measure_test_1'], label='measure_test_1')
            # plt.plot(ik_output['Time'], ik_output['measure_test_2'], label='measure_test_2')
            # plt.plot(ik_output['Time'], ik_output['measure_test_3'], label='measure_test_3')
            # plt.plot(ik_output['Time'], ik_output['TwrtF33'], label='TwrtF33')
            plt.xlabel('Time')
            plt.ylabel('Angle (degrees)')
            plt.title('AlphaTib, BetaPat, and GammaTib over Time')
            plt.legend()
            plt.show()

        # Example: Basic stats
        print(ik_output.describe())

        # For correlations (useful for stats)
        print(ik_output.corr())
        
        return ik_output