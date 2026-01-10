package com.groundwater1;

import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.classifiers.Evaluation;

import java.util.Random;

public class RandomForestPrediction {

    public static void main(String[] args) throws Exception {

        // Load dataset
        DataSource source = new DataSource("src/main/resources/groundwater.arff");
        Instances data = source.getDataSet();

        // Tell Java which column is output
        data.setClassIndex(data.numAttributes() - 1);

        // Create Random Forest model
        RandomForest rf = new RandomForest();
        rf.setNumIterations(100);
        rf.setMaxDepth(10);

        // Train model
        rf.buildClassifier(data);

        // Test model accuracy
        Evaluation eval = new Evaluation(data);
        eval.crossValidateModel(rf, data, 5, new Random(1));

        // Print result
        System.out.println("Random Forest Results:");
        System.out.println("RMSE: " + eval.rootMeanSquaredError());
        System.out.println("MAE: " + eval.meanAbsoluteError());
        System.out.println("Correlation: " + eval.correlationCoefficient());

        System.out.println("Prediction completed successfully!");
    }
}
