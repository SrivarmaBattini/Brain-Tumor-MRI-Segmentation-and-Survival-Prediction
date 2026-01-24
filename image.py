import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os

def visualize_nii(file_path):
    """
    Loads a .nii file and displays three central orthogonal slices using matplotlib.
    
    Args:
        file_path (str): The path to the .nii or .nii.gz file.
    """
    # Check if the file exists
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    # Load the NIfTI image
    img = nib.load(file_path)
    # Get the image data as a NumPy array (converting to float for consistency)
    img_data = img.get_fdata()

    print(f"Image shape: {img_data.shape}")
    print(f"Image header info: {img.header}")
    print(f"Image affine matrix:\n{img.affine}")

    # Determine the center of the volume to select slices
    # The data can be 3D (x, y, z) or 4D (x, y, z, time)
    if img_data.ndim >= 3:
        # Get the middle slice indices
        mid_x = img_data.shape[0] // 2
        mid_y = img_data.shape[1] // 2
        mid_z = img_data.shape[2] // 2

        # Select slices from the 3 axes (sagittal, coronal, axial)
        # For 4D data, we select the first time point (e.g., img_data[:, :, mid_z, 0])
        if img_data.ndim == 4:
            slice_0 = img_data[mid_x, :, :, 0]
            slice_1 = img_data[:, mid_y, :, 0]
            slice_2 = img_data[:, :, mid_z, 0]
        else:
            slice_0 = img_data[mid_x, :, :]
            slice_1 = img_data[:, mid_y, :]
            slice_2 = img_data[:, :, mid_z]

        # Display the slices
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(slice_0.T, cmap="gray", origin="lower")
        axes[0].set_title("Sagittal Slice")
        axes[1].imshow(slice_1.T, cmap="gray", origin="lower")
        axes[1].set_title("Coronal Slice")
        axes[2].imshow(slice_2.T, cmap="gray", origin="lower")
        axes[2].set_title("Axial Slice")
        
        plt.suptitle(f"Central Slices of: {os.path.basename(file_path)}")
        plt.show()

    else:
        print("This code supports 3D or 4D NIfTI files.")

# --- Example Usage ---
# Replace 'path/to/your/image.nii.gz' with the actual path to your file
# You can also use a simple .nii file
file_path_example = 'F:\Varma\MICCAI_BraTS_2019_Data_Training\HGG\BraTS19_CBICA_ABO_1\BraTS19_CBICA_ABO_1_flair.nii' 
# Example to download a sample file
# !wget github.com -O example4d.nii.gz
# file_path_example = 'example4d.nii.gz'

visualize_nii(file_path_example)
