def count(n):
    for i in range(n):
        print("  [函数里] 准备交出", i)
        yield i
    print("  [函数里] 结束了")

for x in count(3):
    print("[外面] 拿到了", x)
    