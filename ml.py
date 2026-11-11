from toy_tracking.dataset import load_dataset


def main():
    dataset = load_dataset('log.csv')
    print(len(dataset))
    row = dataset[0]
    print(', '.join(x for x in dir(row) if not x.startswith('__')))
    breakpoint()


if __name__ == '__main__':
    main()
