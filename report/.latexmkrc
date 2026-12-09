my @clean_argv;
while (my $arg = shift @ARGV) {
    if ($arg =~ /^-(?:out|aux)-?dir(?:ectory)?$/) { shift @ARGV; next; }
    next if $arg =~ /^-(?:out|aux)-?dir(?:ectory)?=/;
    push @clean_argv, $arg;
}
@ARGV = @clean_argv;

$out_dir = '.build';
$aux_dir = '.build';
$out2_dir = '.';
@out2_exts = ('pdf');
