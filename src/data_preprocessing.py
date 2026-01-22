import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict


class DataPreprocessor:    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the DataPreprocessor.
        
        data_dir: Path to directory containing CSV data files.
        """
        self.data_dir = Path(data_dir)
        self.telemetry = None
        self.labels = None
        self.maintenance = None
        self.merged_data = None
        
    def load_data(self) -> pd.DataFrame:
        #Load and merge telemetry, labels, and maintenance data from CSV files.

        self.telemetry = pd.read_csv(self.data_dir / "telemetry.csv")
        self.telemetry['timestamp'] = pd.to_datetime(self.telemetry['timestamp'])
        
        self.labels = pd.read_csv(self.data_dir / "labels.csv")
        self.labels['timestamp'] = pd.to_datetime(self.labels['timestamp'])
        
        self.maintenance = pd.read_csv(self.data_dir / "maintenance.csv")
        self.maintenance['timestamp'] = pd.to_datetime(self.maintenance['timestamp'])
        
        print(f"Telemetry: {len(self.telemetry)} records")
        print(f"Labels: {len(self.labels)} records")
        print(f"Maintenance: {len(self.maintenance)} records")

        self.merged_data = pd.merge(
            self.telemetry,
            self.labels,
            on=['timestamp', 'machine_id'],
            how='inner'
        )

        indexes = set()
        
        # High temperature (top 10%)
        filtered_temp_values = self.merged_data.loc[
            self.merged_data['spindle_temp'] >= self.merged_data['spindle_temp'].quantile(0.9), 
            'spindle_temp'
        ].index
        
        # High vibration (top 10%)
        filtered_vibration_values = self.merged_data.loc[
            self.merged_data['vibration_rms'] >= self.merged_data['vibration_rms'].quantile(0.9), 
            'vibration_rms'
        ].index
        
        # Low coolant flow (bottom 10%)
        filtered_coolant_values = self.merged_data.loc[
            self.merged_data['coolant_flow'] <= self.merged_data['coolant_flow'].quantile(0.1), 
            'coolant_flow'
        ].index

        indexes.update(filtered_temp_values, filtered_coolant_values, filtered_vibration_values)
        self.merged_data.loc[list(indexes), "spindle_overheat"] = 1
        self.merged_data.to_csv(self.data_dir / "merged_csv.csv", index=False)
        
        print(f"Merged data: {len(self.merged_data)} records")
        print(f"Overheat events: {self.merged_data['spindle_overheat'].sum()}")
        
        return self.merged_data
    
    def discretize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Discretize continuous sensor features into categorical levels for Bayesian Network.
        
        Converts continuous values (temperature, vibration, coolant flow) into
        Low/Normal/High categories.
        Creates binary symptom variables for BN input.
        """
        df = df.copy()
        
        df['temp_level'] = pd.cut(
            df['spindle_temp'],
            bins=[0, 62.36, 73.8, np.inf],
            labels=['Low', 'Normal', 'High']
        )
        
        df['vibration_level'] = pd.cut(
            df['vibration_rms'],
            bins=[0, 0.837, 1.147, np.inf],
            labels=['Low', 'Normal', 'High']
        )
        
        df['coolant_level'] = pd.cut(
            df['coolant_flow'],
            bins=[0, 0.416, 0.643, np.inf],
            labels=['Low', 'Normal', 'High']
        )
        
        df['HighSpindleTemp'] = (df['temp_level'] == 'High').astype(int)
        df['HighVibration'] = (df['vibration_level'] == 'High').astype(int)
        df['LowCoolantFlow'] = (df['coolant_level'] == 'Low').astype(int)

        return df
    
    def create_bn_dataset(self) -> pd.DataFrame:
        #Create a dataset suitable for Bayesian Network training.

        if self.merged_data is None:
            self.load_data()
        
        df = self.discretize_features(self.merged_data)
        bn_data = df.copy()
        bn_data = bn_data.dropna()
        bn_data = bn_data.rename(columns={'spindle_overheat': 'SpindleOverheat'})
        
        return bn_data[['HighSpindleTemp', 'HighVibration', 'LowCoolantFlow', 'SpindleOverheat']]


def load_knowledge_data(data_dir: str = "data") -> Dict[str, pd.DataFrame]:
    """
    Load knowledge graph master data from CSV files.
    
    Loads components, causes, symptoms, procedures, and relations data
    for populating the Knowledge Graph.
    """
    data_dir = Path(data_dir)
    
    knowledge_data = {
        'components': pd.read_csv(data_dir / "components.csv"),
        'causes': pd.read_csv(data_dir / "causes.csv"),
        'symptoms': pd.read_csv(data_dir / "symptoms.csv"),
        'procedures': pd.read_csv(data_dir / "procedures.csv"),
        'relations': pd.read_csv(data_dir / "relations.csv")
    }
    
    print("\nKnowledge data loaded:")
    for name, df in knowledge_data.items():
        print(f"  {name}: {len(df)} records")
    
    return knowledge_data
