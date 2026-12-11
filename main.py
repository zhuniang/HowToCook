from rag.pipeline import Pipeline

def main():
    pipeline = Pipeline()
    pipeline.build_index()

    while True:
        try:
            question = input("请输入问题：\n")
            if question in ("q", "quit", "退出"):
                print("\n再见!")
                break

            print(f"\nUser >> {question}")
            final_answer = pipeline.ask(question=question)
            print(f"\nModel >> {final_answer}")

        except (KeyboardInterrupt, EOFError):
            # Ctrl+C / Ctrl+D：整行输入被中断，打印换行避免 ^C 和提示语粘在一起
            print("\n再见!")
            break


if __name__ == "__main__":
    main()