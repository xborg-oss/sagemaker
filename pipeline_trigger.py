import json
import boto3
import os
import logging

# Set up logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

def lambda_handler(event, context):
    try:
        logger.info("Starting SageMaker pipeline deployment")
        
        from sagemaker.sklearn.processing import SKLearnProcessor
        from sagemaker.huggingface import HuggingFace, HuggingFaceModel
        from sagemaker.processing import ProcessingInput, ProcessingOutput
        from sagemaker.workflow.pipeline import Pipeline
        from sagemaker.workflow.steps import ProcessingStep, TrainingStep
        from sagemaker.inputs import TrainingInput
        from sagemaker.workflow.step_collections import RegisterModel
        from sagemaker.workflow.properties import PropertyFile
        from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
        from sagemaker.workflow.condition_step import ConditionStep, JsonGet
        from sagemaker.workflow.parameters import ParameterString, ParameterInteger, ParameterFloat
        from sagemaker.network import NetworkConfig
        from sagemaker.workflow.steps import CacheConfig
        from sagemaker.session import Session

        sagemaker_session = Session()
        logger.info(f"SageMaker session created: {sagemaker_session}")

        # Get environment variables with error handling
        try:
            role = os.environ["SAGEMAKER_ROLE_ARN"]
            bucket = os.environ["S3_BUCKET"]
            s3_prefix = os.environ["S3_PREFIX"]
            domain_id = os.environ["DOMAIN_ID"]
        except KeyError as e:
            logger.error(f"Missing required environment variable: {e}")
            return {
                "statusCode": 400,
                "body": json.dumps(f"Missing required environment variable: {e}")
            }

        # Pipeline parameters
        model_id = ParameterString(name="ModelId", default_value="distilbert-base-uncased")
        dataset_name = ParameterString(name="DatasetName", default_value="imdb")
        processing_instance_type = ParameterString(name="ProcessingInstanceType", default_value="ml.m5.xlarge")
        processing_instance_count = ParameterInteger(name="ProcessingInstanceCount", default_value=1)
        processing_script = ParameterString(name="ProcessingScript", default_value="./code/preprocessing.py")
        training_entry_point = ParameterString(name="TrainingEntryPoint", default_value="train.py")
        training_source_dir = ParameterString(name="TrainingSourceDir", default_value="./code")
        training_instance_type = ParameterString(name="TrainingInstanceType", default_value="ml.g5.2xlarge")
        training_instance_count = ParameterInteger(name="TrainingInstanceCount", default_value=1)
        evaluation_script = ParameterString(name="EvaluationScript", default_value="./code/evaluate.py")
        threshold_accuracy = ParameterFloat(name="ThresholdAccuracy", default_value=0.8)
        epochs = ParameterString(name="Epochs", default_value="3")
        eval_batch_size = ParameterString(name="EvalBatchSize", default_value="64")
        train_batch_size = ParameterString(name="TrainBatchSize", default_value="32")
        learning_rate = ParameterString(name="LearningRate", default_value="3e-5")
        fp16 = ParameterString(name="Fp16", default_value="True")

        # Cache configuration
        cache_config = CacheConfig(enable_caching=False, expire_after="30d")

        # Preprocessing step
        network_config = NetworkConfig(enable_network_isolation=False)
        sklearn_processor = SKLearnProcessor(
            framework_version="0.23-1",
            instance_type=processing_instance_type,
            instance_count=processing_instance_count,
            base_job_name=f"{s3_prefix}/preprocessing",
            sagemaker_session=sagemaker_session,
            network_config=network_config,
            role=role,
        )

        step_process = ProcessingStep(
            name="ProcessDataForTraining",
            cache_config=cache_config,
            processor=sklearn_processor,
            job_arguments=[
                "--transformers_version", "4.11.0",
                "--pytorch_version", "1.9.0",
                "--model_id", model_id,
                "--dataset_name", dataset_name
            ],
            inputs=[
                ProcessingInput(
                    source=f"s3://{bucket}/{s3_prefix}/code/",
                    destination="/opt/ml/processing/input/code",
                    input_name="code"
                )
            ],
            outputs=[
                ProcessingOutput(
                    output_name="train",
                    destination=f"s3://{bucket}/{s3_prefix}/data/train",
                    source="/opt/ml/processing/train"
                ),
                ProcessingOutput(
                    output_name="test",
                    destination=f"s3://{bucket}/{s3_prefix}/data/test",
                    source="/opt/ml/processing/test"
                ),
                ProcessingOutput(
                    output_name="validation",
                    destination=f"s3://{bucket}/{s3_prefix}/data/validation",
                    source="/opt/ml/processing/validation"
                ),
                ProcessingOutput(
                    output_name="tokenizer",
                    source="/opt/ml/processing/tokenizer.joblib",
                    destination=f"s3://{bucket}/{s3_prefix}/data/tokenizer"
                ),
                ProcessingOutput(
                    output_name="label_encoder",
                    source="/opt/ml/processing/label_encoder.joblib",
                    destination=f"s3://{bucket}/{s3_prefix}/data/label_encoder"
                )
            ],
            code=f"s3://{bucket}/{s3_prefix}/code/preprocessing.py"
        )

        # Training step
        huggingface_estimator = HuggingFace(
            entry_point=training_entry_point,
            source_dir=f"s3://{bucket}/{s3_prefix}/code/",
            base_job_name=f"{s3_prefix}/training",
            instance_type=training_instance_type,
            instance_count=training_instance_count,
            role=role,
            transformers_version="4.11.0",
            pytorch_version="1.9.0",
            py_version="py38",
            hyperparameters={
                "epochs": epochs,
                "eval_batch_size": eval_batch_size,
                "train_batch_size": train_batch_size,
                "learning_rate": learning_rate,
                "model_id": model_id,
                "fp16": fp16
            },
            sagemaker_session=sagemaker_session,
        )

        step_train = TrainingStep(
            name="TrainHuggingFaceModel",
            estimator=huggingface_estimator,
            inputs={
                "train": TrainingInput(
                    s3_data=step_process.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri
                ),
                "test": TrainingInput(
                    s3_data=step_process.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri
                )
            },
            cache_config=cache_config
        )

        # Evaluation step
        script_eval = SKLearnProcessor(
            framework_version="0.23-1",
            instance_type=processing_instance_type,
            instance_count=processing_instance_count,
            base_job_name=f"{s3_prefix}/evaluation",
            sagemaker_session=sagemaker_session,
            network_config=network_config,
            role=role,
        )

        evaluation_report = PropertyFile(
            name="HuggingFaceEvaluationReport",
            output_name="evaluation",
            path="evaluation.json"
        )

        step_eval = ProcessingStep(
            name="HuggingfaceEvalLoss",
            processor=script_eval,
            inputs=[
                ProcessingInput(
                    source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
                    destination="/opt/ml/processing/model"
                ),
                ProcessingInput(
                    source=step_process.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
                    destination="/opt/ml/processing/test"
                ),
                ProcessingInput(
                    source=step_process.properties.ProcessingOutputConfig.Outputs["tokenizer"].S3Output.S3Uri,
                    destination="/opt/ml/processing/tokenizer"
                )
            ],
            outputs=[
                ProcessingOutput(
                    output_name="evaluation",
                    source="/opt/ml/processing/evaluation",
                    destination=f"s3://{bucket}/{s3_prefix}/evaluation_report"
                )
            ],
            code=f"s3://{bucket}/{s3_prefix}/code/evaluate.py",
            property_files=[evaluation_report],
            cache_config=cache_config
        )

        # Register model
        model = HuggingFaceModel(
            model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
            role=role,
            transformers_version="4.11.0",
            pytorch_version="1.9.0",
            py_version="py38",
            sagemaker_session=sagemaker_session,
            code_location=f"s3://{bucket}/{s3_prefix}/code/"
        )

        model_package_group_name = "HuggingFaceModelPackageGroup"
        step_register = RegisterModel(
            name="HuggingFaceRegisterModel",
            model=model,
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=["ml.g5.2xlarge"],
            transform_instances=["ml.g5.2xlarge"],
            model_package_group_name=model_package_group_name,
            approval_status="Approved"
        )

        # Conditional step
        cond_gte = ConditionGreaterThanOrEqualTo(
            left=JsonGet(
                step=step_eval,
                property_file=evaluation_report,
                json_path="eval_accuracy"
            ),
            right=threshold_accuracy
        )

        step_cond = ConditionStep(
            name="CheckHuggingfaceEvalAccuracy",
            conditions=[cond_gte],
            if_steps=[step_register],
            else_steps=[]
        )

        # Define pipeline
        pipeline = Pipeline(
            name="HuggingFaceDemoPipeline",
            parameters=[
                model_id,
                dataset_name,
                processing_instance_type,
                processing_instance_count,
                processing_script,
                training_entry_point,
                training_source_dir,
                training_instance_type,
                training_instance_count,
                evaluation_script,
                threshold_accuracy,
                epochs,
                eval_batch_size,
                train_batch_size,
                learning_rate,
                fp16
            ],
            steps=[step_process, step_train, step_eval, step_cond],
            sagemaker_session=sagemaker_session
        )

        logger.info("Pipeline definition created successfully")

        # Create and execute pipeline
        pipeline.upsert(role_arn=role)
        execution = pipeline.start(
            parameters={
                "ModelId": "distilbert-base-uncased",
                "ThresholdAccuracy": 0.7,
                "Epochs": "3",
                "TrainBatchSize": "32",
                "EvalBatchSize": "64"
            }
        )
        
        logger.info(f"Pipeline execution started: {execution.arn}")
        
        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Pipeline execution started successfully",
                "execution_arn": execution.arn
            })
        }
        
    except Exception as e:
        logger.error(f"Error in pipeline execution: {str(e)}")
        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": "Pipeline execution failed",
                "details": str(e)
            })
        }