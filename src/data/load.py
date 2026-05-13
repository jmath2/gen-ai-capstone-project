# Data loading utilities 

from pathlib import Path
from typing import Union

import pandas as pd

SALES_DATA_PATH = Path("sales_data.csv")

# Load the raw sales data CSV into a pandas DataFrame.
def load_sales_data(path: Union[str, Path] = SALES_DATA_PATH) -> pd.DataFrame:
    
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found at: {path}")

    df = pd.read_csv(path)
    return df
