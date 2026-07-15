import numpy as np

class LinearRegressionFromScratch:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs  
        self.w = None
        self.b = None

    def fit(self, X, y): #fit a line 拟合一条直线
        # n_samples: number of data points, n_features: number of input variables
        # 测试代码中X.shape=(100,1),则n_samples=100, n_features=1
        # shape即是若干个样本，若干个特征(a,b)
        n_samples, n_features = X.shape 
        
        # 1. Initialize weights and bias to zeros
        # 一个用于快速创建一个指定形状、所有元素都为 0 的数组的函数
        self.w = np.zeros(n_features) 
        self.b = 0.0

        # 2. Gradient Descent Loop
        for epoch in range(self.epochs):
            # Linear Algebra: Predict y values for all samples at once (vectorized)
            y_predicted = np.dot(X, self.w) + self.b #预测值
            
            # Calculus: Compute gradients (partial derivatives)
            # loss是关于w，b的函数，loss(w,b)
            # 由MSE数学公式得到，loss对w求偏导
            dw = (2 / n_samples) * np.dot(X.T, (y_predicted - y))
            # loss对b的偏导，loss对b求偏导
            db = (2 / n_samples) * np.sum(y_predicted - y)
            
            # Update parameters
            # ML更新公式，永远朝导数的反方向走，gradient descent 梯度下降
            self.w -= self.lr * dw
            self.b -= self.lr * db
            
            # Print loss every 100 epochs to monitor learning
            if epoch % 50 == 0:
                # mean，计算平均值（MSE，mean squared error，均方误差，平均平方误差）
                # mse，是所有样本纵向误差平方的均值
                # y_predicted - y，就表示y方向误差
                mse = np.mean((y_predicted - y) ** 2) 
                print(f"Epoch {epoch}: Loss (MSE) = {mse:.4f}")

    def predict(self, X):
        return np.dot(X, self.w) + self.b


# --- Test the Code with Dummy Data ---
if __name__ == "__main__":
    # Generate random data: y = 2x + 5 + some random noise
    np.random.seed(42)
    # 给出特征feature
    # X.shape=(100,1)
    # 随机的输入X，X的形状(100,1)：100行1列的矩阵，每个元素在[0,1]间，
    # random：表示随机数模块；rand：表示生成随机数，每个元素都是0~1之间均匀分布的随机数
    # 以下式中的“2”可更改，它不是斜率，而是控制生成训练数据时X落在哪个范围，比如下面的就落在[0,2]
    X = 5 * np.random.rand(100, 1)
    # 给出与特性相对应的标签label或叫做目标值target，并加入噪声使点不会严格落在直线上
    # squeeze()：去掉一个维度
    # y.shape=(100,)
    # 因为X是二维数组，而后面的噪声“np.random.randn(100) * 0.2”是一维的，所以要统一维度
    # randn：标准正态分布（均值0，标准差1）
    # 以下式中的“2”是斜率w，亦可更改，而“5”则是截距b
    # 而加入的噪声中的“0.2”，用来控制噪声的大小，越大点越分散，为0则没有噪声
    y = 2 * X.squeeze() + 5 + np.random.randn(100) * 0.2

    print("Training the model...")
    model = LinearRegressionFromScratch(learning_rate=0.1, epochs=600)
    # 用X和y把模型训练好
    model.fit(X, y)

    print("\n--- Results ---")
    # 输出预测的w和b
    print(f"True weight: 2.0  -> Trained weight: {model.w[0]:.4f}")
    print(f"True bias:   5.0  -> Trained bias:   {model.b:.4f}")
    
    # Make a manual prediction
    # 尝试用拟合的曲线求x=1.5的点的y是多少
    test_x = np.array([[1.5]])
    prediction = model.predict(test_x)
    print(f"Prediction for x=1.5: {prediction[0]:.4f} (Expected close to 8.0)")