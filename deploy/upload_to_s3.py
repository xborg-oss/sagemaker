#!/usr/bin/env python3
"""
Script to upload code files to S3 bucket
"""
import boto3
import os
from pathlib import Path

def upload_code_to_s3():
    """Upload training code to S3"""
    s3_client = boto3.client('s3')
    
    # Configuration from environment variables file
    bucket = "huggingface-mlops-dev-ml-bucket-wwyck6qm-useast2"
    s3_prefix = "hugging-face-pipeline-demo/code"
    
    # Files to upload
    code_files = [
        "preprocessing.py",
        "train.py", 
        "evaluate.py"
    ]
    
    print(f"Uploading code files to s3://{bucket}/{s3_prefix}/")
    
    for file_name in code_files:
        if os.path.exists(file_name):
            s3_key = f"{s3_prefix}/{file_name}"
            
            try:
                s3_client.upload_file(
                    Filename=file_name,
                    Bucket=bucket,
                    Key=s3_key
                )
                print(f"✓ Uploaded {file_name} to s3://{bucket}/{s3_key}")
            except Exception as e:
                print(f"✗ Failed to upload {file_name}: {e}")
        else:
            print(f"✗ File not found: {file_name}")
    
    print("\nCode upload completed!")
    print(f"Files are available at: s3://{bucket}/{s3_prefix}/")

if __name__ == "__main__":
    try:
        upload_code_to_s3()
    except Exception as e:
        print(f"Upload failed: {e}")