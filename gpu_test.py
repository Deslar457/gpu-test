import torch, torchvision
from torch.nn.functional import cross_entropy

def load(train):
    d = torchvision.datasets.CIFAR10("data", train=train, download=True)
    x = torch.tensor(d.data).permute(0, 3, 1, 2).float().cuda()
    return (x / 255 - 0.47) / 0.25, torch.tensor(d.targets).cuda()

x_train, y_train = load(True)
x_test, y_test = load(False)

model = torchvision.models.resnet18(num_classes=10)
model.conv1 = torch.nn.Conv2d(3, 64, 3, padding=1, bias=False)
model.maxpool = torch.nn.Identity()
model.cuda()

opt = torch.optim.SGD(model.parameters(), momentum=0.9, weight_decay=5e-4, nesterov=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=15 * 196)

for epoch in range(15):
    model.train()
    for i in torch.randperm(50_000).cuda().split(256):
        x = x_train[i]
        if torch.rand(1) < 0.5: x = x.flip(3)
        x = x.roll(torch.randint(-4, 5, (2,)).tolist(), (2, 3))
        with torch.autocast("cuda", torch.bfloat16):
            loss = cross_entropy(model(x), y_train[i])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    model.eval()
    with torch.no_grad():
        guesses = torch.cat([model(b).argmax(1) for b in x_test.split(500)])
    print(epoch + 1, f"{(guesses == y_test).float().mean():.1%}")