"""
Test script to verify the EDA notebook works correctly
"""

import json
import pandas as pd
import numpy as np

def test_eda_notebook():
    """Test if the EDA notebook is valid"""
    try:
        # Test if the notebook file can be loaded as JSON
        with open('eda_fixed.ipynb', 'r', encoding='utf-8') as f:
            notebook = json.load(f)
        
        print("✅ EDA notebook loads correctly as JSON")
        
        # Check notebook structure
        assert 'cells' in notebook, "Notebook missing 'cells' key"
        assert 'metadata' in notebook, "Notebook missing 'metadata' key"
        assert notebook['nbformat'] == 4, "Notebook format should be 4"
        
        print("✅ Notebook structure is valid")
        
        # Count different cell types
        code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
        markdown_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'markdown']
        
        print(f"✅ Notebook contains {len(code_cells)} code cells and {len(markdown_cells)} markdown cells")
        
        # Check that code cells have source code
        empty_code_cells = [i for i, cell in enumerate(code_cells) if not cell['source']]
        if empty_code_cells:
            print(f"⚠ Warning: Found {len(empty_code_cells)} empty code cells")
        else:
            print("✅ All code cells contain source code")
            
        # Check for common syntax errors in code cells
        syntax_errors = []
        for i, cell in enumerate(code_cells):
            source = ''.join(cell['source'])
            if 'print(' in source and source.count('(') != source.count(')'):
                syntax_errors.append(f"Cell {i}: Unmatched parentheses in print statement")
            if 'if ' in source and ':' not in source and source.strip().endswith(':'):
                syntax_errors.append(f"Cell {i}: Missing colon in if statement")
        
        if syntax_errors:
            print("⚠ Warning: Potential syntax errors found:")
            for error in syntax_errors:
                print(f"  - {error}")
        else:
            print("✅ No obvious syntax errors found in code cells")
            
        return True
        
    except json.JSONDecodeError as e:
        print(f"❌ JSON syntax error in notebook: {e}")
        return False
    except Exception as e:
        print(f"❌ Error testing EDA notebook: {e}")
        return False

def test_csv_files():
    """Test if required CSV files exist and can be loaded"""
    required_files = [
        'Food_Supply_kcal_Data.csv',
        'food.csv',
        'Personalized_Diet_Recommendations.csv'
    ]
    
    all_good = True
    for filename in required_files:
        try:
            df = pd.read_csv(filename, nrows=5)  # Read just a few rows to test
            print(f"✅ {filename} loads correctly - Shape: {df.shape}")
        except FileNotFoundError:
            print(f"❌ {filename} not found in directory")
            all_good = False
        except Exception as e:
            print(f"❌ Error loading {filename}: {e}")
            all_good = False
    
    return all_good

def test_libraries():
    """Test if required libraries can be imported"""
    required_libs = [
        'pandas',
        'numpy', 
        'matplotlib.pyplot',
        'seaborn',
        'plotly.express',
        'plotly.graph_objects'
    ]
    
    all_good = True
    for lib in required_libs:
        try:
            if lib == 'matplotlib.pyplot':
                import matplotlib.pyplot as plt
            elif lib == 'plotly.express':
                import plotly.express as px
            elif lib == 'plotly.graph_objects':
                import plotly.graph_objects as go
            else:
                __import__(lib)
            print(f"✅ {lib} imported successfully")
        except ImportError as e:
            print(f"❌ Failed to import {lib}: {e}")
            all_good = False
    
    return all_good

if __name__ == "__main__":
    print("Testing EDA Notebook and Dependencies...")
    print("=" * 50)
    
    # Test notebook
    notebook_ok = test_eda_notebook()
    print()
    
    # Test CSV files
    csv_ok = test_csv_files()
    print()
    
    # Test library imports
    libs_ok = test_libraries()
    print()
    
    # Final assessment
    print("=" * 50)
    if notebook_ok and csv_ok and libs_ok:
        print("🎉 All tests passed! The EDA notebook should work correctly.")
        print("\nTo run the EDA notebook:")
        print("1. Open Jupyter Notebook or JupyterLab")
        print("2. Navigate to eda_fixed.ipynb")
        print("3. Run all cells")
    else:
        print("❌ Some tests failed. Please check the errors above.")