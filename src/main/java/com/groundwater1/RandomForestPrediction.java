package com.groundwater1;

import weka.classifiers.trees.RandomForest;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.classifiers.Evaluation;

import java.util.Random;

public class RandomForestPrediction {

    public static void main(String[] args) throws Exception {

        // Load dataset
        DataSource source = new DataSource("src/main/resources/groundwater.arff");
        Instances data = source.getDataSet();

        // Set target column (GroundWaterLevel)
        data.setClassIndex(data.numAttributes() - 1);

        // Create Random Forest model
        RandomForest rf = new RandomForest();
        rf.setNumIterations(100);   // number of trees
        rf.setMaxDepth(10);

        // Train model
        rf.buildClassifier(data);

        // Evaluate accuracy
        Evaluation eval = new Evaluation(data);
        eval.crossValidateModel(rf, data, 5, new Random(1));

        System.out.println("Random Forest Accuracy:");
        System.out.println("RMSE: " + eval.rootMeanSquaredError());
        System.out.println("MAE: " + eval.meanAbsoluteError());

        // -------------------------------
        // 🔥 PREDICTION PART (IMPORTANT)
        // -------------------------------

        // Create new input (example values)
        double rainfall = 140;          // mm
        double temperature = 30;        // °C
        double evaporation = 5.0;       // mm
        double previousLevel = 16.5;    // meters

        // Create instance with same structure
        Instance newInstance = new DenseInstance(data.numAttributes());
        newInstance.setValue(0, rainfall);
        newInstance.setValue(1, temperature);
        newInstance.setValue(2, evaporation);
        newInstance.setValue(3, previousLevel);

        // Set dataset reference
        newInstance.setDataset(data);

        // Predict groundwater level
        double predictedLevel = rf.classifyInstance(newInstance);

        System.out.println("\nPredicted Groundwater Level (Depth): "
                + predictedLevel + " meters");

        System.out.println("Prediction completed successfully!");
    }
}
