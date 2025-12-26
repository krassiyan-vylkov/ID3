#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>
#include <algorithm>
#include <limits>
#include <cmath>
#include <iomanip>
#include <random>
#include <map>
#include <unordered_map>
#include <memory>

const double split = 0.8;
const int folds = 10;

//values for the prepruning
const int N = 2;
const int K = 30;
const double G = 0.07;

//values for postpruning
const int ALPHA = 0.0095;

struct DataInstance {
    std::string medicalDataClass;
    std::vector<std::string> attributes;

    DataInstance(std::string& medicalDataClass, std::vector<std::string>& attributes): medicalDataClass(medicalDataClass),attributes(attributes) {

    }
};

struct Node {
    bool isLeaf = false;
    std::string instanceClass;
    int splitAttributeIndex = -1;
    std::unordered_map<std::string, std::unique_ptr<Node>> children;
};

//comparator so we can sort dataSet by medical data class
bool comp(const DataInstance& data1, const DataInstance& data2) {
    return data1.medicalDataClass.compare(data2.medicalDataClass) < 0;
}

void loadDataSet(std::string& fileName, std::vector<DataInstance>& dataSet) {
    std::ifstream f(fileName);
    std::string inputString;

    while(std::getline(f, inputString)) {
        std::stringstream input(inputString);
        std::string medicalDataClass;
        std::vector<std::string> attributes;

        std::getline(input, medicalDataClass, ',');
        std::string currAttribute;
        while (std::getline(input, currAttribute, ',')) {
            attributes.push_back(currAttribute);
        }

        DataInstance nextMedData(medicalDataClass, attributes);
        dataSet.push_back(nextMedData);
    }
}

void printSet(std::vector<DataInstance> set) {
    for (int i = 0; i < set.size(); i++) {
        std::cout << i + 1 << " " << set[i].medicalDataClass;
        for (int j = 0; j < set[i].attributes.size(); j++) {
            std::cout << "," << set[i].attributes[j];
        }
        std::cout << std::endl;
    }
}

void fillBlanks(std::vector<DataInstance>& dataSet, std::vector<std::string>& classes, std::vector<int>& instancesPerClass) {
    int currClassFirstIndex = 0;
    for (int classIndex = 0; classIndex < classes.size(); classIndex++) {
        for (int dataIndex = currClassFirstIndex; dataIndex < currClassFirstIndex + instancesPerClass[classIndex]; dataIndex++) {
            for (int attrIndex = 0; attrIndex < dataSet[dataIndex].attributes.size(); attrIndex++) {
                if (dataSet[dataIndex].attributes[attrIndex] == "?") {
                    std::unordered_map<std::string, int> attributesCounter;
                    int mostMet = 0;
                    std::string mostMetValue = "?";
                    for (int sameClassDataIndex = currClassFirstIndex; sameClassDataIndex < currClassFirstIndex + instancesPerClass[classIndex]; sameClassDataIndex++) {
                        if (dataSet[sameClassDataIndex].attributes[attrIndex] != "?") {
                            attributesCounter[dataSet[sameClassDataIndex].attributes[attrIndex]]++;
                        }
                    }
                    for (auto p : attributesCounter) {
                        if (p.second >= mostMet) {
                            mostMetValue = p.first;
                            mostMet = p.second;
                        }
                    }
                    dataSet[dataIndex].attributes[attrIndex] = mostMetValue;
                }
            }
        }
        currClassFirstIndex += instancesPerClass[classIndex];
    }
}

double calculateEntropy(const std::vector<DataInstance>& dataSet) {
    double entropy = 0;
    std::unordered_map<std::string, int> instancesPerClass;
    for (int dataInstanceIndex = 0; dataInstanceIndex < dataSet.size(); dataInstanceIndex++) {
        instancesPerClass[dataSet[dataInstanceIndex].medicalDataClass]++;
    }
    int instancesTotallCount = dataSet.size();
    for (auto& p : instancesPerClass) {
        double probability = p.second /(double) instancesTotallCount;
        entropy = entropy - probability * std::log2(probability);
    }

    return entropy;
}

double calculateInformationGain(const std::vector<DataInstance>& dataSet, int attributeIndex) {
    double dataSetEntropy = calculateEntropy(dataSet);
    double subsetsEntropy = 0;
    std::unordered_map<std::string, std::vector<DataInstance>> splitByAttrValues;
    for (int dataInstanceIndex = 0; dataInstanceIndex < dataSet.size(); dataInstanceIndex++) {
        splitByAttrValues[dataSet[dataInstanceIndex].attributes[attributeIndex]].push_back(dataSet[dataInstanceIndex]);
    }

    for (auto& p : splitByAttrValues) {
        double proportion = p.second.size() / (double)dataSet.size();
        subsetsEntropy = subsetsEntropy + proportion * calculateEntropy(p.second);
    }
    double informationGain = dataSetEntropy - subsetsEntropy;
    return informationGain;
}


std::unique_ptr<Node> constructTree(const std::vector<DataInstance>& dataSet,const std::vector<int>& attributes,const int currDepth,const int maxDepth,const int minInstancesPerLeaf, double minInformationGain) {
    std::unique_ptr<Node> node = std::make_unique<Node>();

    bool dataHasSameClass = true;
    for (int instanceIndex = 1; instanceIndex < dataSet.size(); instanceIndex++) {
        if (dataSet[instanceIndex].medicalDataClass != dataSet[0].medicalDataClass) {
            dataHasSameClass = false;
            break;
        }
    }
    if (dataHasSameClass) {
        node->isLeaf = true;
        node->instanceClass = dataSet[0].medicalDataClass;
        return node;
    }

    std::unordered_map<std::string, int> instancesPerClass;
    for (int instanceIndex = 0; instanceIndex < dataSet.size(); instanceIndex++) {
        instancesPerClass[dataSet[instanceIndex].medicalDataClass]++;
    }
    int maxInstancesPerClass = 0;
    std::string majorityClass = "";
    for (auto& p : instancesPerClass) {
        if (p.second > maxInstancesPerClass) {
            maxInstancesPerClass = p.second;
            majorityClass = p.first;
        }
    }
    node->instanceClass = majorityClass;

    if (currDepth >= maxDepth) {
        node->isLeaf = true;
        return node;
    }

    if (attributes.size() == 0) {
        node->isLeaf = true;
        return node;
    }

    int bestAttribute = -1;
    double bestInformationGain = -1;

    for (int index = 0; index < attributes.size(); index++) {
        double attributeInformationGain = calculateInformationGain(dataSet, attributes[index]);
        if (attributeInformationGain > bestInformationGain) {
            bestInformationGain = attributeInformationGain;
            bestAttribute = attributes[index];
        }
    }
    if (bestInformationGain < minInformationGain) {
        node->isLeaf = true;
        return node;
    }
    node->splitAttributeIndex = bestAttribute;

    std::vector<int> remainingAttributes;
    for (int i = 0; i < attributes.size(); i++) {
        if (attributes[i] != bestAttribute) {
            remainingAttributes.push_back(attributes[i]);
        }
    }

    std::unordered_map <std::string, std::unique_ptr<Node>> children;
    std::unordered_map<std::string, std::vector<DataInstance>> splitSetByAttribute;
    for (int instanceIndex = 0; instanceIndex < dataSet.size() ; instanceIndex++) {
        splitSetByAttribute[dataSet[instanceIndex].attributes[bestAttribute]].push_back(dataSet[instanceIndex]);
    }

    bool hasAChild = false;
    for (auto& p : splitSetByAttribute) {
        if (p.second.size() < minInstancesPerLeaf) {
            continue;
        }

        node->children[p.first] = constructTree(p.second, remainingAttributes, currDepth + 1, maxDepth, minInstancesPerLeaf, minInformationGain);
        hasAChild = true;
    }

    if (!hasAChild) {
        node->isLeaf = true;
    }
    return node;
}

std::string predict(const Node* treeRoot,const DataInstance& sample) {
    if (treeRoot->isLeaf) {
        return treeRoot->instanceClass;
    }
    std::string currNodeBestAttrValue = sample.attributes[treeRoot->splitAttributeIndex];
    auto iter = treeRoot->children.find(currNodeBestAttrValue);

    if (iter == treeRoot->children.end()) {
        return treeRoot->instanceClass;
    }

    return predict(iter->second.get(), sample);
}

double accuracy(const Node* treeRoot, std::vector<DataInstance> testSet) {
    int correctPredictions = 0;
    for (int i = 0; i < testSet.size(); i++) {
        std::string prediction = predict(treeRoot, testSet[i]);
        if (prediction == testSet[i].medicalDataClass) {
            //std::cout << prediction << std::endl;
            correctPredictions++;
        }
    }
    return correctPredictions / (double)testSet.size();
}


//count leafes for Minimal Cost Complexity Pruning
int countLeaves(Node* node) {
    if (node->isLeaf) {
        return 1;
    }

    int count = 0;
    for (auto& child : node->children)
        count += countLeaves(child.second.get());
    return count;
}

//could use 1 - predict(...)
double calculateError(Node* tree, const std::vector<DataInstance>& dataSet) {
    int errors = 0;
    for (int i = 0; i < dataSet.size(); i++) {
        if (predict(tree, dataSet[i]) != dataSet[i].medicalDataClass) {
            errors++;
        }
    }
    return errors /(double) dataSet.size();
}

void costComplexityPrune(Node* root, Node* node, const std::vector<DataInstance>& validationSet,const double alpha) {
    if (node->isLeaf) {
        return;
    }

    for (auto& child : node->children) {
        costComplexityPrune(root, child.second.get(), validationSet, alpha);
    }

    double errorBefore = calculateError(root, validationSet);
    int leafCountBefore = countLeaves(root);

    auto backupChildren = std::move(node->children);

    node->children.clear();
    node->isLeaf = true;

    double errorAfter = calculateError(root, validationSet);
    int leafCountAfter = countLeaves(root);

    double costBefore = errorBefore + alpha * leafCountBefore;
    double costAfter = errorAfter + alpha * leafCountAfter;

    if (costAfter > costBefore) {
        node->children = std::move(backupChildren);
        node->isLeaf = false;
    }
}

//reduced error pruning - needs validation set,used test set for mode1 or mode2, use mode3 for validation set
bool reducedErrorPruning(Node* root, Node* currNode, std::vector<DataInstance> validationSet, double& bestAccuracy) {
    if (currNode->isLeaf) {
        return false;
    }

    bool madeChanges = false;
    for (auto& c : currNode->children) {
        if (reducedErrorPruning(root, c.second.get(), validationSet, bestAccuracy)) {
            madeChanges = true;
        }
    }

    auto backupChildren = std::move(currNode->children);
    currNode->isLeaf = true;
    currNode->children.clear();

    double newAccuracy = accuracy(root, validationSet);

    if (newAccuracy >= bestAccuracy) {
        bestAccuracy = newAccuracy;
        return true;
    }
    else {
        currNode->children = std::move(backupChildren);
        currNode->isLeaf = false;
        return madeChanges;
    }
}

void splitTrainSetIntoValidationAndTrainSets(std::vector<DataInstance>& trainSet, std::vector<DataInstance>& reducedTrainSet, std::vector<DataInstance>& validationSet,
    std::vector<int> trainSetInstancesPerClass, std::vector<int>& newTrainSetInstancesPerClass) {

    std::vector<int> ValidationSetInstancesPerClass;

    for (int classIndex = 0; classIndex < trainSetInstancesPerClass.size(); classIndex++) {
        int newtrainSetInstancesToAdd = trainSetInstancesPerClass[classIndex] * split;
        int ValidationSetInstancesToAdd = trainSetInstancesPerClass[classIndex] - newtrainSetInstancesToAdd;
        newTrainSetInstancesPerClass.push_back(newtrainSetInstancesToAdd);
        ValidationSetInstancesPerClass.push_back(ValidationSetInstancesToAdd);
    }
    int currDataInstanceIndex = 0;
    for (int classIndex = 0; classIndex < trainSetInstancesPerClass.size(); classIndex++) {
        for (int trainSetInstanceIndex = 0; trainSetInstanceIndex < newTrainSetInstancesPerClass[classIndex]; trainSetInstanceIndex++) {
            reducedTrainSet.push_back(trainSet[currDataInstanceIndex]);
            currDataInstanceIndex++;
        }
        for (int testSetInstanceIndex = 0; testSetInstanceIndex < ValidationSetInstancesPerClass[classIndex]; testSetInstanceIndex++) {
            validationSet.push_back(trainSet[currDataInstanceIndex]);
            currDataInstanceIndex++;
        }
    }
}


void nFoldCrossValidation(int numberOfFolds,const std::vector<DataInstance>& trainSet,const std::vector<std::string>& classes,const std::vector<int>& instancesPerClass,
    const std::vector<int>& attributes, const int maxDepth, const int minInstancesPerLeaf, double minInformationGain, bool MCCPflagRaised, bool REPraisedFlag) {

    std::vector<std::vector<int>> foldSplitsIndexesPerClass(classes.size(), std::vector<int>(numberOfFolds + 1));
    for (int classIndex = 0; classIndex < classes.size(); classIndex++) {
        int startingIndex = 0;
        for (int j = 0; j < classIndex; j++) {
            startingIndex += instancesPerClass[j];
        }
        for (int currFold = 0; currFold < numberOfFolds; currFold++) {
            int currFoldStartIndexPerClass = startingIndex + instancesPerClass[classIndex] / (double) numberOfFolds * currFold;
            foldSplitsIndexesPerClass[classIndex][currFold] = currFoldStartIndexPerClass;
        }
        foldSplitsIndexesPerClass[classIndex][numberOfFolds] = startingIndex + instancesPerClass[classIndex];
    }
    
    std::vector<double> accuraciesPerFold;
    
    for (int foldIndex = 0; foldIndex < numberOfFolds; foldIndex++) {
        std::vector<DataInstance> foldTrainSet;
        std::vector<DataInstance> foldTestSet;

        for (int classIndex = 0; classIndex < classes.size(); classIndex++) {
            int classStart = foldSplitsIndexesPerClass[classIndex][0];
            int classEnd = foldSplitsIndexesPerClass[classIndex][numberOfFolds];
            int classTestStart = foldSplitsIndexesPerClass[classIndex][foldIndex];
            int classTestEnd = foldSplitsIndexesPerClass[classIndex][foldIndex + 1];

            for (int dataInstanceIndex = classStart; dataInstanceIndex < classTestStart; dataInstanceIndex++) {
                foldTrainSet.push_back(trainSet[dataInstanceIndex]);
            }
            for (int dataInstanceIndex = classTestStart; dataInstanceIndex < classTestEnd; dataInstanceIndex++) {
                foldTestSet.push_back(trainSet[dataInstanceIndex]);
            }
            for (int dataInstanceIndex = classTestEnd; dataInstanceIndex < classEnd; dataInstanceIndex++) {
                foldTrainSet.push_back(trainSet[dataInstanceIndex]);
            }
        }

        const int currDepth = 0;
        std::unique_ptr<Node> treeRoot = constructTree(foldTrainSet, attributes, currDepth, maxDepth, minInstancesPerLeaf, minInformationGain);

        if (MCCPflagRaised) {
            costComplexityPrune(treeRoot.get(), treeRoot.get(), foldTestSet, ALPHA);
        }
        if (REPraisedFlag) {
            double bestAccuracy = accuracy(treeRoot.get(), foldTestSet);

            bool prunedTree = false;
            do {
                prunedTree = reducedErrorPruning(treeRoot.get(), treeRoot.get(), foldTestSet, bestAccuracy);
            } while (prunedTree);
        }

        double currFoldAccuracy = accuracy(treeRoot.get(), foldTestSet);
        accuraciesPerFold.push_back(currFoldAccuracy * 100);

    }
    double accuracySum = 0;
    std::cout << "2. " << numberOfFolds << "-Fold Cross-Validation Results:" << std::endl;
    std::cout << std::endl;
    for (int i = 0; i < accuraciesPerFold.size(); i++) {
        accuracySum += accuraciesPerFold[i];
        std::cout << "   Accuracy Fold " << i + 1 << ": " << accuraciesPerFold[i] << "%" << std::endl;
    }
    double averargeAccuracy = accuracySum / accuraciesPerFold.size();
    std::cout << std::endl;
    std::cout << "   Average accuracy: " << averargeAccuracy << "%" << std::endl;

    double deviationSum = 0;
    for (int i = 0; i < accuraciesPerFold.size(); i++) {
        deviationSum = pow(accuraciesPerFold[i] - averargeAccuracy, 2) + deviationSum;
    }
    double standardDeviation = sqrt(deviationSum / accuraciesPerFold.size());
    std::cout << "   Standard deviation: " << standardDeviation << "%" << std::endl;

    
}

void ID3(std::vector<DataInstance>& dataSet) {
    //getting class and number of instances of each class
    std::sort(dataSet.begin(), dataSet.end(), comp);

    std::vector<std::string> classes;
    std::vector<int> instancesPerClass;
    std::string currClass = dataSet[0].medicalDataClass;
    int currClassCount = 1;
    for (int i = 1; i < dataSet.size(); i++) {
        if (currClass != dataSet[i].medicalDataClass) {
            classes.push_back(currClass);
            instancesPerClass.push_back(currClassCount);
            currClass = dataSet[i].medicalDataClass;
            currClassCount = 0;
        }
        currClassCount++;
    }
    classes.push_back(currClass);
    instancesPerClass.push_back(currClassCount);

    fillBlanks(dataSet, classes, instancesPerClass);

    std::random_device rd;
    std::mt19937 rng(rd());

    //shuffling each class
    int currBegin = 0;
    for (int i = 0; i < classes.size(); i++) {
        std::shuffle(dataSet.begin() + currBegin, dataSet.begin() + currBegin + instancesPerClass[i], rng);
        currBegin += instancesPerClass[i];
    }

    //splitting dataset into train and test sets
    std::vector<int> trainSetInstancesPerClass;
    std::vector<int> testSetInstancesPerClass;
    std::vector<DataInstance> trainSet, testSet;

    for (int classIndex = 0; classIndex < classes.size(); classIndex++) {
        int trainSetInstancesToAdd = instancesPerClass[classIndex] * split;
        int testSetInstancesToAdd = instancesPerClass[classIndex] - trainSetInstancesToAdd;
        trainSetInstancesPerClass.push_back(trainSetInstancesToAdd);
        testSetInstancesPerClass.push_back(testSetInstancesToAdd);
    }
    int currDataInstanceIndex = 0;
    for (int classIndex = 0; classIndex < trainSetInstancesPerClass.size(); classIndex++) {
        for (int trainSetInstanceIndex = 0; trainSetInstanceIndex < trainSetInstancesPerClass[classIndex]; trainSetInstanceIndex++) {
            trainSet.push_back(dataSet[currDataInstanceIndex]);
            currDataInstanceIndex++;
        }
        for (int testSetInstanceIndex = 0; testSetInstanceIndex < testSetInstancesPerClass[classIndex]; testSetInstanceIndex++) {
            testSet.push_back(dataSet[currDataInstanceIndex]);
            currDataInstanceIndex++;
        }
    }

    //attributes represented by their index
    std::vector<int> attributes;
    for (int i = 0; i < dataSet[0].attributes.size();i++) {
        attributes.push_back(i);
    }
    
    int maxTreeDepth = attributes.size();
    int minInstancesPerLeaf = 0;
    double minInformationGain = 0;

    int mode;
    std::cin >> mode;
    std::string flagStr;
    std::getline(std::cin, flagStr);

    if (mode == 3) {
        std::vector<DataInstance> newTrainSet;
        std::vector<DataInstance> validationSet;
        std::vector<int> newTrainSetInstancesPerClass;
        splitTrainSetIntoValidationAndTrainSets(trainSet, newTrainSet, validationSet, trainSetInstancesPerClass, newTrainSetInstancesPerClass);

        for (char c : flagStr) {
            if (c == 'N') {
                maxTreeDepth = N;
            }
            else if (c == 'K') {
                minInstancesPerLeaf = K;
            }
            else if (c == 'G') {
                minInformationGain = G;
            }
        }

        const int currDepth = 0;
        std::unique_ptr<Node> treeRoot = constructTree(newTrainSet, attributes, currDepth, maxTreeDepth, minInstancesPerLeaf, minInformationGain);

        bool MCCPflagRaised = false;
        bool REPflagRaised = false;
        for (char c : flagStr) {
            if (c == 'C') {
                costComplexityPrune(treeRoot.get(), treeRoot.get(), validationSet, ALPHA);
                MCCPflagRaised = true;
            }
            else if (c == 'E') {
                double bestAccuracy = accuracy(treeRoot.get(), validationSet);
                bool REPflagRaised = true;

                bool prunedTree = false;
                do {
                    prunedTree = reducedErrorPruning(treeRoot.get(), treeRoot.get(), validationSet, bestAccuracy);
                } while (prunedTree);
            }
        }
        double newTrainAccuracy = accuracy(treeRoot.get(), newTrainSet) * 100;
        std::cout << "1. Train Set Accuracy:" << std::endl;
        std::cout << "   Accuracy: " << std::fixed << std::setprecision(2) << newTrainAccuracy << "%" << std::endl;
        std::cout << std::endl;

       nFoldCrossValidation(folds, newTrainSet, classes, newTrainSetInstancesPerClass, attributes, maxTreeDepth, minInstancesPerLeaf, minInformationGain, MCCPflagRaised, REPflagRaised);


       double testAccuracy = accuracy(treeRoot.get(), testSet) * 100;
        std::cout << std::endl;
        std::cout << "3. Test Set Accuracy:" << std::endl;
        std::cout << "   Accuracy: " << std::fixed << std::setprecision(2) << testAccuracy << "%" << std::endl;


        return;
    }


    if (mode == 0 || mode == 2) {
        for (char c : flagStr) {
            if (c == 'N') {
                maxTreeDepth = N;
            }
            else if(c =='K') {
                minInstancesPerLeaf = K;
            }
            else if(c == 'G') {
                minInformationGain = G;
            }
        }
    }

    const int currDepth = 0;
    std::unique_ptr<Node> treeRoot = constructTree(trainSet, attributes, currDepth, maxTreeDepth, minInstancesPerLeaf, minInformationGain);

    bool MCCPflagRaised = false;
    bool REPflagRaised = false;
    if (mode == 1 || mode == 2) {
        for (char c : flagStr) {
            if (c == 'C') {
                costComplexityPrune(treeRoot.get(), treeRoot.get(), testSet, ALPHA);
                MCCPflagRaised = true;
            }
            else if (c == 'E') {
                double bestAccuracy = accuracy(treeRoot.get(), testSet);
                bool REPflagRaised = true;

                bool prunedTree = false;
                do {
                    prunedTree = reducedErrorPruning(treeRoot.get(), treeRoot.get(), testSet, bestAccuracy);
                } while (prunedTree);
            }
        }
    }

    double trainAccuracy = accuracy(treeRoot.get(), trainSet) * 100;

    std::cout << "1. Train Set Accuracy:" << std::endl;
    std::cout << "   Accuracy: " << std::fixed << std::setprecision(2) << trainAccuracy << "%" << std::endl;
    std::cout << std::endl;

    nFoldCrossValidation(folds,trainSet, classes, trainSetInstancesPerClass, attributes, maxTreeDepth, minInstancesPerLeaf, minInformationGain, MCCPflagRaised, REPflagRaised);

    double testAccuracy = accuracy(treeRoot.get(), testSet) * 100;
    std::cout << std::endl;
    std::cout << "3. Test Set Accuracy:" << std::endl;
    std::cout << "   Accuracy: " << std::fixed << std::setprecision(2) << testAccuracy << "%" << std::endl;

}
/*
FLAGS:
N - const for max tree depth
K - min leaf instances
G - min info gain

E - reduced error pruning /suspicious results :(/
X - Chi square /havent done/
C - Minimal cost-complexity pruning
*/

int main()
{
    std::string fileName = "breast-cancer.data";
    std::vector<DataInstance> dataSet;
    loadDataSet(fileName, dataSet);

    ID3(dataSet);

    return 0;
}
