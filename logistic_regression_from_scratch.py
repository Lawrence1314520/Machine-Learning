import numpy as np


class LogisticRegressionFromScratch:
    def __init__(self, learning_rate=0.1, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.w = None
        self.b = None

    # ------------------------------
    # Sigmoid Function
    # ------------------------------
    # 把任何实数压缩到 (0,1)
    # 可以理解成输出属于类别1的概率
    #
    # x=-10 -> 0.000045
    # x=0   -> 0.5
    # x=10  -> 0.99995
    #
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    # ------------------------------
    # Train Model
    # ------------------------------
    def fit(self, X, y):

        # X.shape = (样本数, 特征数)
        n_samples, n_features = X.shape

        # 初始化参数
        self.w = np.zeros(n_features)
        self.b = 0.0

        # Gradient Descent
        for epoch in range(self.epochs):

            # Step1
            # Linear Part
            #
            # z = wx+b
            #
            linear = np.dot(X, self.w) + self.b

            # Step2
            # Pass through Sigmoid
            #
            # 得到属于类别1的概率
            # 把linear映射(maps)到[0,1](概率)
            y_predicted = self.sigmoid(linear)

            # ------------------------------
            # Cross Entropy Loss
            #
            # 为了避免log(0)
            # 加一个极小值
            # ------------------------------
            epsilon = 1e-15
            # loss计算方法与线性回归不同
            # 线性回归采用的是loss(w,b)=(y_pred-y)^2
            # 逻辑回归采用的是loss(w,b)=-[ylog(p)+(1-y)log(1-p)]
            loss = -np.mean(
                y * np.log(y_predicted + epsilon)
                +
                (1 - y) * np.log(1 - y_predicted + epsilon)
            )

            # ------------------------------
            # Compute Gradient
            #
            # 注意：
            # 看起来和Linear Regression几乎一样
            #
            # 这是一个非常漂亮的数学结果
            # 不需要现在死记
            # 以后我们会推导为什么
            # ------------------------------
            # 采用链式法则(chain rule)求dw和db
            # 依赖关系：L->p->z->w,b
            dw = (1 / n_samples) * np.dot(
                X.T,
                (y_predicted - y)
            )

            db = (1 / n_samples) * np.sum(
                y_predicted - y
            )

            # Gradient Descent
            self.w -= self.lr * dw
            self.b -= self.lr * db

            if epoch % 50 == 0:
                print(f"Epoch {epoch}: Loss = {loss:.4f}")

    # ------------------------------
    # 返回概率
    # ------------------------------
    def predict_probability(self, X):

        linear = np.dot(X, self.w) + self.b

        return self.sigmoid(linear)

    # ------------------------------
    # 返回类别
    #
    # >=0.5
    #
    # 输出1
    #
    # <0.5
    #
    # 输出0
    # ------------------------------
    def predict(self, X):

        probabilities = self.predict_probability(X)

        return (probabilities >= 0.5).astype(int)


# ----------------------------------------------------
# Test
# ----------------------------------------------------

if __name__ == "__main__":

    np.random.seed(42)

    # ------------------------------
    # 生成模拟数据
    #
    # 学习时间(小时)
    # ------------------------------
    '''
    uniform distribution
    np.random.uniform(min,max,shape)
    '''
    X = np.random.uniform(0, 10, (100, 1))
    # ------------------------------
    # 真正的规律
    #
    # 学习超过5小时
    #
    # 大概率通过
    #
    # 否则不通过
    #
    # 加一点随机扰动
    # ------------------------------

    linear = X.squeeze() - 5

    # linear.shape=(3,)
    # linear[i]=X[i]-5
    # 下面的“-2”用来控制曲线陡峭程度
    probability = 1 / (1 + np.exp(-2 * linear))

    # 以下为什么不是probability>0.5? 
    # 因为代码中写法更接近现实世界，不会过严格的边界划分
    # 学习时间长的人通常更容易通过，但不是百分之百；学习时间短的人通常更难通过，也不是百分之百。
    # astype作用是类型转换，“(probability > np.random.rand(100))”得到的是True或False
    # astype把它们各自转化为1或0
    y = (probability > np.random.rand(100)).astype(int)

    print("Training Logistic Regression...")

    model = LogisticRegressionFromScratch(
        learning_rate=0.5,
        epochs=600
    )

    model.fit(X, y)

    print("\n----------------------------")
    print("Training Finished")
    print("----------------------------")

    print(f"Weight : {model.w[0]:.4f}")
    print(f"Bias   : {model.b:.4f}")

    print()

    test_hours = np.array([[2]])
    prob = model.predict_probability(test_hours)
    pred = model.predict(test_hours)

    print(f"Study 2 hours")
    print(f"Probability of passing = {prob[0]:.4f}")
    print(f"Prediction = {pred[0]}")

    print()

    test_hours = np.array([[8]])
    prob = model.predict_probability(test_hours)
    pred = model.predict(test_hours)

    print(f"Study 8 hours")
    print(f"Probability of passing = {prob[0]:.4f}")
    print(f"Prediction = {pred[0]}")