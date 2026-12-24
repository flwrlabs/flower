"""Paper model architectures adapted from tum-pbs/CRAFT."""

from torch import nn
from torch.nn import functional as F
from torch.nn import init


def _weights_init(module):
    """Initialize network weights using Kaiming (He) initialization."""
    if isinstance(module, nn.Linear | nn.Conv2d):
        init.kaiming_normal_(module.weight)


class LambdaLayer(nn.Module):
    """A wrapper module that applies an arbitrary lambda function to input tensors."""

    def __init__(self, lambd):
        """Initialize the LambdaLayer with a callable function."""
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        """Apply the stored lambda function to the input tensor."""
        return self.lambd(x)


class BasicBlock(nn.Module):
    """Basic residual block for ResNet architectures."""

    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        """Initialize a BasicBlock."""
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            # CIFAR ResNet option A downsamples the identity and pads its channels.
            self.shortcut = LambdaLayer(
                lambda x: F.pad(
                    x[:, :, ::2, ::2], (0, 0, 0, 0, planes // 4, planes // 4)
                )
            )

    def forward(self, x):
        """Forward pass through the BasicBlock."""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """CIFAR-style ResNet architecture for 32x32 images."""

    def __init__(self, block, num_blocks, num_classes=10):
        """Initialize a CIFAR-style ResNet."""
        super().__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64, num_classes)
        self.apply(_weights_init)

    def _make_layer(self, block, planes, num_blocks, stride):
        """Create a stage (layer) consisting of multiple residual blocks."""
        # Only the first block in a stage downsamples; later blocks preserve resolution.
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for block_stride in strides:
            layers.append(block(self.in_planes, planes, block_stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass through the ResNet."""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        # PyTorch's compiled pooling function is callable at runtime.
        out = F.avg_pool2d(out, out.size()[3])  # pylint: disable=not-callable
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def replace_bn_with_gn(module):
    """Recursively replace all BatchNorm2d layers with GroupNorm."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_features = child.num_features
            # One group matches the channel-wise LayerNorm used by the paper.
            setattr(module, name, nn.GroupNorm(num_groups=1, num_channels=num_features))
        else:
            replace_bn_with_gn(child)


class FemnistMLP(nn.Module):
    """Two-hidden-layer MLP for 62 FEMNIST classes."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 62)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Classify flattened grayscale images."""
        x = self.relu(self.fc1(x.flatten(1)))
        return self.fc3(self.relu(self.fc2(x)))


class CifarCNN(nn.Module):
    """Two-convolution CNN used for the paper's CIFAR experiments."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 5)
        self.conv2 = nn.Conv2d(64, 64, 5)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 5 * 5, 384)
        self.fc2 = nn.Linear(384, 192)
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(192, num_classes)

    def forward(self, x):
        """Extract spatial features before applying the classifier."""
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x))).flatten(1)
        x = self.relu(self.dropout1(self.fc1(x)))
        x = self.relu(self.dropout2(self.fc2(x)))
        return self.fc3(x)


def make_model(dataset: str, model_name: str) -> nn.Module:
    """Select the paper architecture and class count for the dataset."""
    if dataset == "femnist" and model_name in {"auto", "mlp"}:
        return FemnistMLP()
    if dataset in {"cifar10", "cifar100"}:
        # Size the classifier for the dataset while sharing the CIFAR feature layers.
        num_classes = 100 if dataset == "cifar100" else 10
        if model_name == "cnn":
            return CifarCNN(num_classes)

        # CIFAR ResNets each have three equally sized residual stages.
        blocks = {"auto": 3, "resnet20": 3, "resnet56": 9, "resnet110": 18}
        if model_name in blocks:
            model = ResNet(
                BasicBlock, [blocks[model_name]] * 3, num_classes=num_classes
            )
            replace_bn_with_gn(model)
            return model
    raise ValueError(f"Unsupported dataset/model combination: {dataset}/{model_name}")
