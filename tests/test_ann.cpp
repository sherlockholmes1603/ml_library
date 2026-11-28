#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <algorithm>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../include/ANN.hpp"
#include "../include/tensor.hpp"

#ifndef ANN_DATA_PATH
#define ANN_DATA_PATH "iris.data"
#endif

// -----------------------------------------------------------------------------
// Iris loader
// Format: one row per line, "5.1,3.5,1.4,0.2,Iris-setosa".
// Unparseable lines (empty lines, the classic headerless-file quirks) are
// skipped. Returns false if the file is missing or too little survives parsing.
// -----------------------------------------------------------------------------
namespace
{
struct IrisData
{
    Eigen::MatrixXf X; // (n, 4)
    Eigen::MatrixXf Y; // (n, 3) one-hot
};

bool load_iris(const std::string &path, IrisData &out)
{
    std::ifstream file(path);
    if (!file.is_open())
        return false;

    static const std::map<std::string, int> label_index = {
        {"iris-setosa", 0},
        {"iris-versicolor", 1},
        {"iris-virginica", 2},
    };

    std::vector<std::vector<float>> xs;
    std::vector<int> ys;
    std::string line;

    while (std::getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;

        std::vector<std::string> tokens;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ','))
            tokens.push_back(tok);
        if (tokens.size() < 5)
            continue;

        std::vector<float> feats(4);
        bool ok = true;
        for (int j = 0; j < 4; j++)
        {
            try
            {
                feats[j] = std::stof(tokens[j]);
            }
            catch (...)
            {
                ok = false; // header or corrupt line — skip it
                break;
            }
        }
        if (!ok)
            continue;

        std::string label = tokens[4];
        std::transform(label.begin(), label.end(), label.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });

        auto it = label_index.find(label);
        if (it == label_index.end())
            continue;

        xs.push_back(feats);
        ys.push_back(it->second);
    }

    if (xs.size() < 30)
        return false;

    int n = (int)xs.size();
    out.X.resize(n, 4);
    out.Y = Eigen::MatrixXf::Zero(n, 3);
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < 4; j++)
            out.X(i, j) = xs[i][j];
        out.Y(i, ys[i]) = 1.0f;
    }
    return true;
}

// Z-score each feature column
void normalize(Eigen::MatrixXf &X)
{
    for (int j = 0; j < X.cols(); j++)
    {
        float m = X.col(j).mean();
        float s = std::sqrt((X.col(j).array() - m).square().mean());
        if (s < 1e-8f)
            s = 1.0f;
        X.col(j) = (X.col(j).array() - m) / s;
    }
}
} // namespace

class IrisAnnTest : public ::testing::Test
{
protected:
    Eigen::MatrixXf X_train, Y_train, X_test, Y_test;

    void SetUp() override
    {
        IrisData d;
        if (!load_iris(ANN_DATA_PATH, d))
            GTEST_SKIP() << "Iris dataset not available at '" << ANN_DATA_PATH
                         << "' (download is attempted by CMake at configure time).";

        normalize(d.X);

        // Deterministic 80/20 split
        std::vector<int> idx(d.X.rows());
        std::iota(idx.begin(), idx.end(), 0);
        std::mt19937 rng(42);
        std::shuffle(idx.begin(), idx.end(), rng);
        int n_train = (int)(idx.size() * 0.8f);

        int n_test = (int)idx.size() - n_train;
        X_train.resize(n_train, 4);
        Y_train.resize(n_train, 3);
        X_test.resize(n_test, 4);
        Y_test = Eigen::MatrixXf::Zero(n_test, 3);

        for (int i = 0; i < n_train; i++)
        {
            X_train.row(i) = d.X.row(idx[i]);
            Y_train.row(i) = d.Y.row(idx[i]);
        }
        for (int i = n_train; i < (int)idx.size(); i++)
        {
            int k = i - n_train;
            X_test.row(k) = d.X.row(idx[i]);
            Y_test.row(k) = d.Y.row(idx[i]);
        }
    }

    int count_correct(ANN &model, const Eigen::MatrixXf &X, const Eigen::MatrixXf &Y)
    {
        Tensor Xin(X);
        Tensor *preds = model.predict(&Xin);
        int correct = 0;
        for (int i = 0; i < preds->rows(); i++)
        {
            int truth;
            Y.row(i).maxCoeff(&truth);
            if ((int)(*preds)(i, 0) == truth)
                correct++;
        }
        delete preds;
        return correct;
    }
};

// ----------------------------- Behavior tests -------------------------------

TEST_F(IrisAnnTest, LossDecreasesWithEpochs)
{
    srand(7); // reproducible xavier init
    ANN model({4, 8, 3}, "Adam", 0.02f);

    Tensor X(X_train);
    Tensor Y(Y_train);

    float early = model.fit(&X, &Y, 20, 0);
    float late = model.fit(&X, &Y, 200, 0);

    EXPECT_LT(late, early) << "early=" << early << " late=" << late;
}

TEST_F(IrisAnnTest, HeldOutAccuracyAboveThreshold)
{
    srand(7);
    ANN model({4, 10, 3}, "Adam", 0.02f);

    Tensor X(X_train);
    Tensor Y(Y_train);
    model.fit(&X, &Y, 400, 0);

    int correct = count_correct(model, X_test, Y_test);
    float acc = (float)correct / (float)X_test.rows();
    EXPECT_GT(acc, 0.85f) << "held-out accuracy=" << acc;
}

TEST_F(IrisAnnTest, ProbabilitiesAreWellFormed)
{
    srand(7);
    ANN model({4, 8, 3}, "Adam", 0.02f);

    Tensor Xin(X_test);
    Tensor *p = model.predict_proba(&Xin);
    ASSERT_EQ(p->rows(), X_test.rows());
    ASSERT_EQ(p->cols(), 3);
    for (int i = 0; i < p->rows(); i++)
    {
        EXPECT_NEAR(p->data.row(i).sum(), 1.0f, 1e-4f);
        EXPECT_GE(p->data.row(i).minCoeff(), 0.0f);
    }
    delete p;
}

TEST_F(IrisAnnTest, NoTensorLeakFromTrainingLoop)
{
    long long before = Tensor::active_tensors;
    {
        srand(7);
        ANN model({4, 8, 3}, "Adam", 0.02f);
        Tensor X(X_train);
        Tensor Y(Y_train);
        model.fit(&X, &Y, 30, 0);

        Tensor *probs = model.predict_proba(&X);
        delete probs;
        Tensor *pred = model.predict(&X);
        delete pred;
    } // model destroyed here — its parameter tensors must be gone too
    EXPECT_EQ(Tensor::active_tensors, before)
        << "Leaked tensors: " << (Tensor::active_tensors - before);
}

// ------------------- Dataset-free sanity test (XOR) -------------------------

TEST(AnnTest, XorToyProblem)
{
    Eigen::MatrixXf X(4, 2);
    X << 0, 0,
        0, 1,
        1, 0,
        1, 1;
    Eigen::MatrixXf Y(4, 1);
    Y << 0, 1, 1, 0;

    Tensor Xin(X);
    Tensor Yin(Y);

    srand(3);
    ANN model({2, 8, 1}, "Adam", 0.1f, "tanh");
    float final_loss = model.fit(&Xin, &Yin, 2000, 0);

    EXPECT_LT(final_loss, 0.2f) << "XOR did not fit, loss=" << final_loss;
}
