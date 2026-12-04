import argparse


def main():
    parser = argparse.ArgumentParser(description='Convert a dataset to Arrow')
    parser.add_argument('--dataset', default='mmimdb',
                        choices=('mmimdb', 'food101', 'hatememes', 'hateful_memes'))
    parser.add_argument('--root', required=True, help='Extracted dataset directory')
    parser.add_argument('--target', required=True, help='Output Arrow directory')
    args = parser.parse_args()
    if args.dataset == 'mmimdb':
        from clip.utils.write_mmimdb import make_arrow
    elif args.dataset == 'food101':
        from clip.utils.write_food101 import make_arrow
    else:
        from clip.utils.write_hatememes import make_arrow
    make_arrow(args.root, args.target)


if __name__ == '__main__':
    main()
