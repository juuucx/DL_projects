import torch
import torch.nn as nn



# 1. 创建类继承 nn.Module类 ，moddule类相当于 一个 很多工具的箱子
class ModelDemo(nn.Module):
    # todo: 构建神经网络 ， 即 每层有几个神经元
    def __init__(self):
        # todo：调用父类 的 __init__ 方法
        super().__init__()
        # todo：定义隐藏层和输出层  神经元个数
        self.linear1 = nn.Linear(3, 3)
        self.linear2 = nn.Linear(3, 2)
        self.linear_out = nn.Linear(2, 3)  # 改名区分输出变量

        # todo ：对 每层 神经网络的 权重 和 偏置 做初始化
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)
        #         todo ： nonlinearity ='relu' 使其按照relu激活函数特点生成初始数据
        nn.init.kaiming_normal_(self.linear2.weight, nonlinearity='relu')
        nn.init.zeros_(self.linear2.bias)

    # 前向传播 forward（注释笔误forword已修正）
    def forward(self, x, **kwargs):
        # 第一层 加权求和 ，激活值计算
        x = torch.sigmoid(self.linear1(x))
        # 第二层计算
        x = torch.relu(self.linear2(x))
        # 输出层计算
        x = torch.softmax(self.linear_out(x), dim=-1)
        return x

# todo：创建 模型预测函数
def train():
    # todo：创建神经网络对象
    my_model = ModelDemo()
    print('my-model->', my_model)

    # todo：构造5个样本，特征维度3
    data = torch.randn(size=(5, 3))
    print('data->', data)
    print('data->shape', data.shape)

    # todo：调用神经网络模型对象进行训练
    output = my_model(data)
    print('output :', output)
    print("output.shape :", output.shape)

    print('===================计算和查看模型参数========================')
    # summary只传特征维度，不带batch

    # 遍历打印所有参数
    for name, param in my_model.named_parameters():
        print('name->', name)
        print('param->', param)


if __name__ == '__main__':
    train()



# 继承 父类nn.model --> 初始化父类 定义神经元个数 、初始化参数 （定义神经网络） --> 定义forword（） 定义每一层激活函数
# --> 主函数 生成对象 调用train（）函数进行 训练